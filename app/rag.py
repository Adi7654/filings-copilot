"""Retrieve evidence, ask the LLM to answer only from it, and return cited sources."""
import re
import time

from app import llm
from app.retrieval import Chunk, retrieve
from app.settings import TOP_K

SYSTEM_PROMPT = """You are a financial research assistant. You answer questions about public \
companies using excerpts from their SEC Form 10-K filings.

Rules:
- Use ONLY the numbered sources provided. Do not use outside knowledge.
- Cite every factual claim with its source number in square brackets, e.g. [2] or [1][4].
- If the sources do not contain the answer, say so plainly and state what they do cover.
- Quote figures, dates and percentages exactly as written in the sources.
- For questions about several companies, organize the answer by company.
- Be concise: lead with the direct answer, then the key supporting points."""

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def normalize_citations(text: str) -> str:
    """Rewrite other citation styles to [n]: 【1】, 【1†L3-L8】, [Source 2], [1-3] -> [1][2][3]."""
    text = re.sub(r"\u3010\s*(\d+)[^\u3011]*\u3011", r"[\1]", text)                 # 【1†...】
    text = re.sub(r"\[\s*(?:source|src|doc)\s*(\d+)\s*\]", r"[\1]", text, flags=re.I)  # [Source 2]
    def expand(m):
        a, b = int(m.group(1)), int(m.group(2))
        return "".join(f"[{i}]" for i in range(a, b + 1)) if 0 < b - a < 10 else m.group(0)
    return re.sub(r"\[(\d+)\s*[-\u2013]\s*(\d+)\]", expand, text)                     # [1-3]


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    sources = "\n\n".join(f"[{i}] {c.label}\n{c.content}" for i, c in enumerate(chunks, start=1))
    return f"Question: {question}\n\nSources:\n\n{sources}"


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    nums = []
    for group in CITATION_RE.findall(answer):
        for part in group.split(","):
            i = int(part)
            if 1 <= i <= n_sources and i not in nums:
                nums.append(i)
    return nums


def answer(question: str, k: int = TOP_K, tickers: list[str] | None = None,
           fiscal_year: int | None = None, include_content: bool = False, **models) -> dict:
    """include_content: add each source's full text (the evaluation judge needs it; the API doesn't)."""
    t_start = time.perf_counter()
    retrieval = retrieve(question, k=k, tickers=tickers, fiscal_year=fiscal_year,
                         embed_model=models.get("embed_model"), rerank_model=models.get("rerank_model"))
    chunks = retrieval.chunks

    if not chunks:
        text, reply = "I couldn't find any relevant passages in the loaded 10-K filings.", None
    else:
        reply = (models.get("chat") or llm.chat)([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, chunks)},
        ])
        text = normalize_citations(reply.text)

    cited = cited_numbers(text, len(chunks))
    return {
        "question": question,
        "answer": text,
        "companies": retrieval.tickers,
        "search_query": retrieval.search_query,
        "sources": [
            {
                "n": i,
                "cited": i in cited,
                "ticker": c.ticker,
                "fiscal_year": c.fiscal_year,
                "item": c.item,
                "section": c.section_title,
                "url": c.source_url,
                "rerank_score": None if c.rerank_score is None else round(c.rerank_score, 3),
                "snippet": c.content[:400],
                **({"chunk_id": c.chunk_id, "label": c.label, "content": c.content} if include_content else {}),
            }
            for i, c in enumerate(chunks, start=1)
        ],
        "model": reply.model if reply else None,
        "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens} if reply else None,
        "timings_ms": {
            **{key: round(v) for key, v in retrieval.timings_ms.items()},
            "llm_ms": round(reply.latency_ms) if reply else 0,
            "total_ms": round((time.perf_counter() - t_start) * 1000),
        },
    }
