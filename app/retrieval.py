"""Hybrid retrieval: vector search + keyword search, fused with RRF, then reranked.

    question ─┬─► vector search (pgvector, top 30) ─┐
              └─► keyword search (Postgres FTS, 30) ┴─► RRF fusion ─► cross-encoder rerank ─► top k

When the question names companies, each company is searched separately and the final
list is interleaved, so a comparison question gets evidence for every company named.
"""
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

from app.companies import detect_tickers, strip_companies
from app.settings import CANDIDATES_PER_SEARCH, RERANK_MODEL, TOP_K
from ingest.config import EMBED_MODEL
from ingest.db import connect, to_vector

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge v1.5 query instruction
RRF_K = 60  # standard constant from the RRF paper; larger = flatter weighting across ranks

STOPWORDS = set("""a an and are as at be by did do does for from has have how in is it its of on or
our than that the their them there these they this to was were what when where which who why will with
would can could should about across between compare compared vs versus company companies did report reported
year years fy filing filings 10-k tell me say said says describe describes explain give show
overview summarize summary""".split())

COLUMNS = "chunk_id, ticker, fiscal_year, item, section_title, source_url, content"


@dataclass
class Chunk:
    chunk_id: str
    ticker: str
    fiscal_year: int
    item: str
    section_title: str
    source_url: str
    content: str
    rrf_score: float = 0.0
    rerank_score: float | None = None

    @property
    def label(self) -> str:
        return f"{self.ticker} 10-K FY{self.fiscal_year} | Item {self.item}: {self.section_title}"


@dataclass
class RetrievalResult:
    chunks: list[Chunk]
    tickers: list[str]
    timings_ms: dict[str, float] = field(default_factory=dict)
    search_query: str = ""
    candidate_ids: list[str] = field(default_factory=list)  # everything the reranker chose from


# --- models (loaded once, on first use) ----------------------------------------------------
@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


# --- search primitives --------------------------------------------------------------------
def keyword_query(question: str) -> str | None:
    """Turn a question into an OR-style tsquery: 'supply | chain | taiwan'.

    plainto_tsquery would AND every word together, which almost never matches a full question.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in STOPWORDS and len(w) > 1]
    return " | ".join(dict.fromkeys(words)) or None


def _filters(tickers: list[str] | None, fiscal_year: int | None) -> tuple[str, list]:
    clauses, params = [], []
    if tickers:
        clauses.append("ticker IN (" + ", ".join(["%s"] * len(tickers)) + ")")
        params += tickers
    if fiscal_year:
        clauses.append("fiscal_year = %s")
        params.append(fiscal_year)
    return (" AND ".join(clauses), params)


def vector_search(cur, qvec: str, n: int, tickers=None, fiscal_year=None) -> list[Chunk]:
    where, params = _filters(tickers, fiscal_year)
    cur.execute(
        f"SELECT {COLUMNS} FROM chunks {'WHERE ' + where if where else ''} "
        f"ORDER BY embedding <=> %s::vector LIMIT %s",
        params + [qvec, n],
    )
    return [Chunk(*row) for row in cur.fetchall()]


def keyword_search(cur, question: str, n: int, tickers=None, fiscal_year=None) -> list[Chunk]:
    tsq = keyword_query(question)
    if not tsq:
        return []
    where, params = _filters(tickers, fiscal_year)
    cur.execute(
        f"SELECT {COLUMNS} FROM chunks, to_tsquery('english', %s) q "
        f"WHERE tsv @@ q {'AND ' + where if where else ''} "
        f"ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s",
        [tsq] + params + [n],
    )
    return [Chunk(*row) for row in cur.fetchall()]


def rrf_fuse(*ranked_lists: list[Chunk], k: int = RRF_K) -> list[Chunk]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (k + rank)."""
    by_id: dict[str, Chunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            kept = by_id.setdefault(chunk.chunk_id, chunk)
            kept.rrf_score += 1.0 / (k + rank)
    return sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)


def rerank(question: str, chunks: list[Chunk], model=None) -> list[Chunk]:
    if not chunks:
        return []
    model = model or reranker()
    scores = model.predict([(question, c.content) for c in chunks])
    for c, s in zip(chunks, scores):
        c.rerank_score = float(s)
    return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)


def interleave(groups: list[list[Chunk]], k: int) -> list[Chunk]:
    """Round-robin across groups so every company gets a share of the k slots."""
    out, i = [], 0
    while len(out) < k and any(i < len(g) for g in groups):
        for g in groups:
            if i < len(g) and len(out) < k:
                out.append(g[i])
        i += 1
    return out


def known_tickers(cur) -> set[str]:
    cur.execute("SELECT DISTINCT ticker FROM chunks")
    return {r[0] for r in cur.fetchall()}


# --- main entry point -----------------------------------------------------------------------
MODES = ("vector", "keyword", "hybrid", "hybrid_rerank")


def retrieve(question: str, k: int = TOP_K, tickers: list[str] | None = None,
             fiscal_year: int | None = None, embed_model=None, rerank_model=None,
             mode: str = "hybrid_rerank", candidates: int | None = None) -> RetrievalResult:
    """mode: which retrieval stages to use (the evaluation compares them).
    candidates: how many passages each search returns per company (default CANDIDATES_PER_SEARCH).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    timings = {}
    conn = connect()
    try:
        cur = conn.cursor()
        if tickers is None:
            tickers = detect_tickers(question, known=known_tickers(cur))
        tickers = [t.upper() for t in tickers]

        # Search each company with the topic only (company names would dominate inside their own filing).
        topic = strip_companies(question, tickers) if tickers else question
        if len(keyword_query(topic) or "") < 3:   # nothing left, e.g. "Tell me about Apple"
            topic = question

        t0 = time.perf_counter()
        qvec = to_vector((embed_model or embedder()).encode(QUERY_PREFIX + topic, normalize_embeddings=True))
        timings["embed_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        # One search per named company (or one unfiltered search if none named).
        scopes = [[t] for t in tickers] if tickers else [None]
        per_scope = []
        total = candidates or CANDIDATES_PER_SEARCH
        n = total if len(scopes) == 1 else max(10, total // len(scopes))
        for scope in scopes:
            vec = vector_search(cur, qvec, n, scope, fiscal_year) if mode != "keyword" else []
            kw = keyword_search(cur, topic, n, scope, fiscal_year) if mode != "vector" else []
            fused = rrf_fuse(vec, kw) if mode.startswith("hybrid") else (vec or kw)
            per_scope.append(fused[:n])
        timings["search_ms"] = (time.perf_counter() - t0) * 1000
    finally:
        conn.close()

    candidate_ids = [c.chunk_id for group in per_scope for c in group]
    t0 = time.perf_counter()
    if mode == "hybrid_rerank":
        ranked = [rerank(topic, list(group), rerank_model) for group in per_scope]
    else:
        ranked = per_scope
    timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

    chunks = interleave(ranked, k)
    return RetrievalResult(chunks=chunks, tickers=tickers, timings_ms=timings, search_query=topic,
                           candidate_ids=candidate_ids)
