"""Day 2 tests. Unit tests need nothing; DB tests run only if Postgres is reachable."""
import hashlib

import numpy as np
import pytest

from app.companies import detect_tickers
from app.rag import build_user_prompt, cited_numbers
from app.retrieval import Chunk, interleave, keyword_query, rrf_fuse


def mk(cid, ticker="AAPL", content="text"):
    return Chunk(cid, ticker, 2026, "1A", "Risk Factors", "http://x", content)


# ---------- company detection ----------
@pytest.mark.parametrize("q,expected", [
    ("Compare Apple and Dell's supply-chain risks", ["AAPL", "DELL"]),
    ("What did Microsoft say about AI?", ["MSFT"]),
    ("How exposed are NVDA and AMD to Taiwan?", ["NVDA", "AMD"]),
    ("AT&T vs Verizon network spending", ["T", "VZ"]),
    ("Risks at Johnson & Johnson and McDonald's", ["JNJ", "MCD"]),
    ("What is our target market for apple pie?", []),       # lowercase common words are not companies
    ("Which companies mention tariffs?", []),
    ("Goldman Sachs versus Morgan Stanley capital rules", ["GS", "MS"]),
])
def test_detect_tickers(q, expected):
    assert detect_tickers(q) == expected


@pytest.mark.parametrize("q,tickers,expected", [
    ("What supply-chain risks do Apple and Dell report?", ["AAPL", "DELL"], "What supply-chain risks do report?"),
    ("Compare Apple and Dell's supply-chain risks", ["AAPL", "DELL"], "Compare supply-chain risks"),
    ("AT&T vs Verizon network spending", ["T", "VZ"], "network spending"),
    ("Compare risks between Goldman Sachs and Morgan Stanley", ["GS", "MS"], "Compare risks"),
])
def test_strip_companies_leaves_topic(q, tickers, expected):
    from app.companies import strip_companies
    assert strip_companies(q, tickers) == expected


def test_detect_tickers_filters_unknown():
    assert detect_tickers("Apple and Dell", known={"AAPL"}) == ["AAPL"]


# ---------- search helpers ----------
def test_keyword_query_is_or_of_content_words():
    assert keyword_query("What supply chain risks did Apple report in 2025?") == "supply | chain | risks | apple | 2025"
    assert keyword_query("what is the") is None


def test_rrf_rewards_agreement_between_lists():
    a, b, c = mk("a"), mk("b"), mk("c")
    fused = rrf_fuse([a, b, c], [mk("c"), mk("b")])
    # Chunks found by both searches outrank one found only by one search, even at rank 1
    assert {x.chunk_id for x in fused[:2]} == {"b", "c"} and fused[2].chunk_id == "a"
    assert len(fused) == 3


def test_interleave_shares_slots_across_companies():
    g1 = [mk(f"a{i}", "AAPL") for i in range(5)]
    g2 = [mk(f"d{i}", "DELL") for i in range(1)]
    out = interleave([g1, g2], 4)
    assert [c.chunk_id for c in out] == ["a0", "d0", "a1", "a2"]


# ---------- prompt + citations ----------
def test_prompt_numbers_sources_with_labels():
    p = build_user_prompt("Q?", [mk("a", content="alpha"), mk("b", "DELL", "beta")])
    assert "[1] AAPL 10-K FY2026 | Item 1A: Risk Factors\nalpha" in p
    assert "[2] DELL 10-K FY2026" in p and p.startswith("Question: Q?")


def test_cited_numbers():
    assert cited_numbers("A [1]. B [2][3]. C [3, 1]. Bad [9].", 4) == [1, 2, 3]


# ---------- integration with a real Postgres (skipped if not running) ----------
class FakeEmbedder:
    def get_sentence_embedding_dimension(self):
        return 384

    def encode(self, texts, normalize_embeddings=True):
        single = isinstance(texts, str)
        out = []
        for t in [texts] if single else texts:
            v = np.zeros(384)
            for w in t.lower().split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        return out[0] if single else np.array(out)


class FakeReranker:
    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(d.lower().split())) for q, d in pairs]


@pytest.fixture
def loaded_db(tmp_path, monkeypatch):
    """Loads a tiny corpus into a SEPARATE test database. Never touches your real data.

    Opt in by setting TEST_DATABASE_URL to an empty database, e.g.
    postgresql://copilot:copilot@localhost:5432/filings_test
    """
    import os

    from ingest import config, db
    test_url = os.getenv("TEST_DATABASE_URL")
    if not test_url:
        pytest.skip("set TEST_DATABASE_URL to run database tests")
    if test_url == config.DATABASE_URL:
        pytest.fail("TEST_DATABASE_URL must differ from DATABASE_URL: these tests drop the chunks table")
    monkeypatch.setattr(db, "DATABASE_URL", test_url)
    try:
        db.connect().close()
    except Exception:
        pytest.skip("test database not reachable")
    import json

    import ingest.embed_load as el
    texts = {
        "AAPL": ["supply chain depends on manufacturing partners in Asia and Taiwan", "iPhone revenue growth"],
        "DELL": ["supply chain disruption from component shortages in Asia", "PC demand cycle",
                 "Dell Technologies Dell brand Dell products Dell services and Dell customers"],
        "MSFT": ["Azure cloud growth and artificial intelligence investment", "gaming segment"],
    }
    path = tmp_path / "chunks.jsonl"
    with path.open("w") as f:
        for t, bodies in texts.items():
            for i, body in enumerate(bodies):
                f.write(json.dumps({"chunk_id": f"{t}_{i}", "ticker": t, "fiscal_year": 2026, "item": "1A",
                                    "section_title": "Risk Factors", "chunk_index": i, "source_url": "u",
                                    "content": body, "embed_text": body}) + "\n")
    monkeypatch.setattr(el, "CHUNKS_PATH", path)
    el.load(reset=True, model=FakeEmbedder())
    yield


def test_retrieve_balances_named_companies(loaded_db):
    from app.retrieval import retrieve
    r = retrieve("Compare Apple and Dell supply chain risks in Asia", k=4,
                 embed_model=FakeEmbedder(), rerank_model=FakeReranker())
    assert r.tickers == ["AAPL", "DELL"]
    assert {c.ticker for c in r.chunks} == {"AAPL", "DELL"}
    assert r.chunks[0].chunk_id == "AAPL_0" and r.chunks[1].chunk_id == "DELL_0"


def test_retrieve_without_companies_searches_all(loaded_db):
    from app.retrieval import retrieve
    r = retrieve("cloud artificial intelligence investment", k=2,
                 embed_model=FakeEmbedder(), rerank_model=FakeReranker())
    assert r.tickers == [] and r.chunks[0].chunk_id == "MSFT_0"


def test_answer_end_to_end_with_fake_llm(loaded_db):
    from app.llm import LLMReply
    from app.rag import answer
    seen = {}

    def fake_chat(messages):
        seen["prompt"] = messages[1]["content"]
        return LLMReply("Apple relies on Asian partners [1]; Dell faces shortages [2].", "fake", 5.0, 100, 20)

    r = answer("Apple and Dell supply chain risks in Asia", k=4, embed_model=FakeEmbedder(),
               rerank_model=FakeReranker(), chat=fake_chat)
    assert "[1] AAPL 10-K" in seen["prompt"]
    assert [s["cited"] for s in r["sources"]][:2] == [True, True]
    assert r["companies"] == ["AAPL", "DELL"] and r["usage"]["input_tokens"] == 100
    assert set(r["timings_ms"]) >= {"embed_ms", "search_ms", "rerank_ms", "llm_ms", "total_ms"}


# ---------- LLM fallback ----------
class FakeAPIError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.status_code = code
        self.body = {"message": message}


class FakeResp:
    class _Msg:
        content = " hello "

    class _Choice:
        message = None

    def __init__(self, model):
        choice = self._Choice()
        choice.message = self._Msg()
        self.choices = [choice]
        self.model = model
        self.usage = type("U", (), {"prompt_tokens": 3, "completion_tokens": 1})()


def test_chat_falls_back_when_main_model_overloaded(monkeypatch):
    import app.llm as L
    calls = []

    def fake_complete(messages, model, temperature, max_retries=4, **kw):
        calls.append(model)
        if model == "main":
            raise FakeAPIError(503, "The model is overloaded.")
        return FakeResp(model)

    monkeypatch.setattr(L, "_complete", fake_complete)
    monkeypatch.setattr(L, "LLM_FALLBACK_MODELS", ["backup"])
    r = L.chat([{"role": "user", "content": "hi"}], model="main")
    assert calls == ["main", "backup"] and r.model == "backup" and r.text == "hello"


def test_chat_does_not_fall_back_on_bad_request(monkeypatch):
    import app.llm as L

    def fake_complete(messages, model, temperature, max_retries=4, **kw):
        raise FakeAPIError(400, "Invalid model name")

    monkeypatch.setattr(L, "_complete", fake_complete)
    monkeypatch.setattr(L, "LLM_FALLBACK_MODELS", ["backup"])
    with pytest.raises(RuntimeError, match="400: Invalid model name"):
        L.chat([{"role": "user", "content": "hi"}], model="main")


def test_company_names_do_not_drown_the_topic(loaded_db):
    """Inside Dell's filing, a chunk that just repeats 'Dell' must not beat the supply-chain chunk."""
    from app.retrieval import retrieve
    r = retrieve("What supply chain risks do Apple and Dell report?", k=4,
                 embed_model=FakeEmbedder(), rerank_model=FakeReranker())
    dell = [c.chunk_id for c in r.chunks if c.ticker == "DELL"]
    assert dell[0] == "DELL_0"
    assert r.search_query == "What supply chain risks do report?"
