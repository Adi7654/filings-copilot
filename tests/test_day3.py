"""Day 3 tests: metrics and helpers (no DB), plus end-to-end eval scripts on a test database."""
import json

import pytest

from evals.metrics import answer_scores, first_gold_rank, retrieval_metrics
from evals.common import parse_json


# ---------- metrics ----------
def test_first_gold_rank():
    assert first_gold_rank(["a", "b", "c"], ["c"]) == 3
    assert first_gold_rank(["a", "b"], ["z"]) is None


def test_retrieval_metrics_single():
    retrieved = [("x", "AAPL", "7"), ("g", "AAPL", "1A"), ("y", "AAPL", "1A")]
    m = retrieval_metrics(retrieved, ["g"], [("AAPL", "1A")], candidate_ids=["x", "g", "y", "z"], ks=(1, 3))
    assert m["hit@1"] == 0.0 and m["hit@3"] == 1.0 and m["mrr"] == 0.5
    assert m["section_hit"] == 1.0 and m["company_cover"] == 1.0 and m["candidate_recall"] == 1.0


def test_retrieval_metrics_compare_partial():
    retrieved = [("a1", "AAPL", "1A"), ("d9", "DELL", "7")]
    m = retrieval_metrics(retrieved, ["a1", "d1"], [("AAPL", "1A"), ("DELL", "1A")], candidate_ids=["a1"], ks=(1,))
    assert m["gold_recall"] == 0.5 and m["company_cover"] == 1.0 and m["candidate_recall"] == 0.5


def test_section_hit_without_exact_chunk():
    m = retrieval_metrics([("n", "MSFT", "1A")], ["g"], [("MSFT", "1A")], [], ks=(1,))
    assert m["hit@1"] == 0.0 and m["section_hit"] == 1.0


def test_answer_scores():
    s = answer_scores({"claims_total": 4, "claims_supported": 3, "correctness": "partial", "refused": False},
                      "single", "ans [1]", n_cited=1)
    assert s == {"faithfulness": 0.75, "fully_faithful": 0.0, "correctness": 0.5, "cited": 1.0, "false_refusal": 0.0}
    s = answer_scores({"claims_total": 0, "claims_supported": 0, "correctness": "incorrect", "refused": True},
                      "single", "not covered", n_cited=0)
    assert s["false_refusal"] == 1.0
    assert answer_scores({"refused": True, "correctness": "correct"}, "unanswerable", "x", 0)["correct_refusal"] == 1.0
    # A judge that over-counts supported claims is capped
    assert answer_scores({"claims_total": 2, "claims_supported": 5, "correctness": "correct"}, "single", "a", 1)["faithfulness"] == 1.0


# ---------- helpers ----------
@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here you go: {"a": 1} hope that helps'])
def test_parse_json(text):
    assert parse_json(text) == {"a": 1}


def test_parse_model_spec():
    from app.llm import parse_model
    from app.settings import LLM_PROVIDER
    assert parse_model("groq:openai/gpt-oss-120b") == ("groq", "openai/gpt-oss-120b")
    assert parse_model("gemini-3.5-flash-lite") == (LLM_PROVIDER, "gemini-3.5-flash-lite")


# ---------- end to end on a test database ----------
LONG = " ".join(["filler"] * 300)


@pytest.fixture
def eval_db(tmp_path, monkeypatch):
    import os

    from ingest import config, db
    test_url = os.getenv("TEST_DATABASE_URL")
    if not test_url:
        pytest.skip("set TEST_DATABASE_URL to run database tests")
    assert test_url != config.DATABASE_URL
    monkeypatch.setattr(db, "DATABASE_URL", test_url)
    import ingest.embed_load as el
    from test_day2 import FakeEmbedder
    rows = []
    for t in ("AAPL", "DELL", "MSFT", "NKE"):
        rows.append((f"{t}_1A_0", t, "1A", f"supply chain risk suppliers Asia components {t.lower()} {LONG}"))
        rows.append((f"{t}_7_0", t, "7", f"revenue growth margin segment results {t.lower()} {LONG}"))
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps({"chunk_id": c, "ticker": t, "fiscal_year": 2026, "item": i,
                                           "section_title": "Sec", "chunk_index": 0, "source_url": "u",
                                           "content": body, "embed_text": body}) for c, t, i, body in rows))
    monkeypatch.setattr(el, "CHUNKS_PATH", path)
    el.load(reset=True, model=FakeEmbedder())
    import evals.common as C
    import evals.generate as G
    monkeypatch.setattr(G, "QUESTIONS_PATH", tmp_path / "questions.jsonl")
    monkeypatch.setattr(G, "SKIPPED_PATH", tmp_path / "skipped.txt")
    return tmp_path


def test_generate_then_rerun_adds_only_missing(eval_db, monkeypatch):
    import evals.generate as G
    calls = []

    def fake_json_chat(system, prompt, model):
        calls.append(prompt)
        if "PAIR 1" in prompt:
            n = prompt.count("PAIR ")
            return {"items": [{"pair": i, "question": f"Compare pair {i}?", "answer": "Both."} for i in range(1, n + 1)]}
        n = prompt.count("\n[") + 1
        items = [{"excerpt": i, "question": f"Q about excerpt {i}?", "answer": "A."} for i in range(1, n + 1)]
        items[0] = {"excerpt": 1, "skip": True}
        return {"items": items}

    monkeypatch.setattr(G, "json_chat", fake_json_chat)
    G.generate(n_single=4, n_compare=1, n_unanswerable=2)
    qs = [json.loads(l) for l in (eval_db / "questions.jsonl").open()]
    assert [q["type"] for q in qs].count("single") == 4
    assert [q["type"] for q in qs].count("compare") == 1 and [q["type"] for q in qs].count("unanswerable") == 2
    comp = next(q for q in qs if q["type"] == "compare")
    assert len(comp["gold_chunks"]) == 2 and len(set(comp["tickers"])) == 2
    golds = [c for q in qs for c in q["gold_chunks"]]
    assert len(golds) == len(set(golds))                  # no passage used twice
    skipped = (eval_db / "skipped.txt").read_text().split()
    assert skipped and not set(skipped) & set(golds)      # skipped passages remembered, not used
    n_calls = len(calls)
    G.generate(n_single=4, n_compare=1, n_unanswerable=2)  # nothing missing -> no new calls, no duplicates
    assert len(calls) == n_calls
    assert len((eval_db / "questions.jsonl").read_text().splitlines()) == 7


def test_retrieval_eval_modes(eval_db, monkeypatch):
    import evals.retrieval_eval as R
    from test_day2 import FakeEmbedder, FakeReranker
    q = eval_db / "questions.jsonl"
    q.write_text(json.dumps({"id": "s001", "type": "single", "question": "What supply chain risk does Dell face?",
                             "reference_answer": "x", "gold_chunks": ["DELL_1A_0"], "gold_sections": [["DELL", "1A"]],
                             "tickers": ["DELL"]}) + "\n")
    monkeypatch.setattr(R, "QUESTIONS_PATH", q)
    monkeypatch.setattr(R, "embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(R, "reranker", lambda: FakeReranker())
    report = R.evaluate(["vector", "keyword", "hybrid", "hybrid_rerank"], candidates=10, k=2)
    for mode, data in report["modes"].items():
        s = data["summary"]["all"]
        assert s["hit@1"] == 1.0 and s["detected_companies"] == 1.0, mode
    assert "| `hybrid_rerank` | 100% |" in R.write_summary(report)


def test_answer_eval_resumes_and_summarizes(eval_db, monkeypatch):
    import evals.answer_eval as A
    from test_day2 import FakeEmbedder, FakeReranker
    q = eval_db / "questions.jsonl"
    q.write_text("\n".join(json.dumps(x) for x in [
        {"id": "s001", "type": "single", "question": "Dell supply chain?", "reference_answer": "Asia suppliers.",
         "gold_chunks": ["DELL_1A_0"], "gold_sections": [["DELL", "1A"]], "tickers": ["DELL"]},
        {"id": "u001", "type": "unanswerable", "question": "What will Apple's stock be?", "reference_answer": "",
         "gold_chunks": [], "gold_sections": [], "tickers": []},
    ]) + "\n")
    monkeypatch.setattr(A, "QUESTIONS_PATH", q)
    monkeypatch.setattr(A, "pace", lambda: None)
    monkeypatch.setattr(A, "embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(A, "reranker", lambda: FakeReranker())

    def fake_answer(question, k, include_content, **models):
        return {"answer": "Dell relies on Asian suppliers [1].", "model": "fake",
                "usage": {"input_tokens": 100, "output_tokens": 10}, "timings_ms": {"total_ms": 1000, "llm_ms": 800},
                "sources": [{"n": 1, "cited": True, "chunk_id": "DELL_1A_0", "label": "DELL 10-K", "content": "Asia"}]}

    judged = []

    def fake_judge(system, prompt, model, **kw):
        judged.append(prompt)
        if "CANNOT be answered" in prompt:
            return {"claims_total": 0, "claims_supported": 0, "correctness": "correct", "refused": True, "notes": "ok"}
        return {"claims_total": 1, "claims_supported": 1, "correctness": "correct", "refused": False, "notes": "ok"}

    monkeypatch.setattr(A, "answer", fake_answer)
    monkeypatch.setattr(A, "json_chat", fake_judge)
    cache = eval_db / "answers.jsonl"
    A.run(cache, limit=1, k=6)
    assert len(cache.read_text().splitlines()) == 1
    A.run(cache, limit=None, k=6)                      # resumes: only the remaining question
    assert len(cache.read_text().splitlines()) == 2 and len(judged) == 2
    md = A.summarize(cache, "test")
    assert "| Faithfulness (claims supported by sources) | 100% |" in md
    assert "| Unanswerable questions correctly refused | 100% |" in md


def test_reasoning_effort_dropped_for_models_that_reject_it(monkeypatch):
    import app.llm as L
    sent = []

    class FakeCompletions:
        def create(self, **kwargs):
            sent.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                err = Exception("Error code: 400 - `reasoning_effort` is not supported with this model")
                err.status_code = 400
                raise err
            return "ok"

    class FakeClient:
        chat = type("C", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(L, "LLM_REASONING_EFFORT", "low")
    monkeypatch.setattr(L, "client", lambda max_retries=4, provider="groq": FakeClient())
    monkeypatch.setattr(L, "_NO_REASONING_EFFORT", set())
    assert L._complete([{"role": "user", "content": "hi"}], "some-model", 0.0) == "ok"
    assert "reasoning_effort" in sent[0] and "reasoning_effort" not in sent[1]
    L._complete([{"role": "user", "content": "hi"}], "some-model", 0.0)   # remembered: no failed first try
    assert len(sent) == 3 and "reasoning_effort" not in sent[2]


def test_normalize_citations():
    from app.rag import cited_numbers, normalize_citations
    text = normalize_citations("A \u30101\u2020L3-L8\u3011. B [Source 2]. C [3-4]. D [1, 2].")
    assert text == "A [1]. B [2]. C [3][4]. D [1, 2]."
    assert cited_numbers(text, 4) == [1, 2, 3, 4]


def test_json_mode_retried_as_plain_text_and_max_tokens_passed(monkeypatch):
    import app.llm as L
    sent = []

    class FakeCompletions:
        def create(self, **kwargs):
            sent.append(dict(kwargs))
            if "response_format" in kwargs:
                err = Exception("Error code: 400 - Failed to generate JSON. Please adjust your prompt.")
                err.status_code = 400
                raise err
            return "ok"

    class FakeClient:
        chat = type("C", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(L, "LLM_REASONING_EFFORT", "")
    monkeypatch.setattr(L, "client", lambda max_retries=4, provider="groq": FakeClient())
    assert L._complete([{"role": "user", "content": "hi"}], "m", 0.0, json_mode=True, max_tokens=900) == "ok"
    assert "response_format" in sent[0] and "response_format" not in sent[1]
    assert sent[1]["max_tokens"] == 900


def test_rejudge_uses_saved_answers_and_one_judge(eval_db, monkeypatch):
    import evals.answer_eval as A
    q = eval_db / "questions.jsonl"
    q.write_text(json.dumps({"id": "s001", "type": "single", "question": "Dell supply chain?",
                             "reference_answer": "Asia.", "gold_chunks": ["DELL_1A_0"],
                             "gold_sections": [["DELL", "1A"]], "tickers": ["DELL"]}) + "\n")
    cache = eval_db / "answers.jsonl"
    cache.write_text(json.dumps({
        "id": "s001", "type": "single", "question": "Dell supply chain?",
        "answer": "Dell relies on Asian suppliers \u30101\u2020L1-L4\u3011.",
        "sources": [{"n": 1, "chunk_id": "DELL_1A_0", "label": "DELL 10-K", "cited": False}],
        "gold_chunks": ["DELL_1A_0"], "judge": {}, "scores": {}, "model": "openai/gpt-oss-120b",
        "judge_model": "openai/gpt-oss-20b", "usage": {"input_tokens": 1, "output_tokens": 1},
        "timings_ms": {"total_ms": 1, "llm_ms": 1}}) + "\n")
    seen = {}

    def fake_judge(system, prompt, model, **kw):
        seen["prompt"], seen["kw"] = prompt, kw
        return {"claims_total": 1, "claims_supported": 1, "correctness": "correct", "refused": False,
                "notes": "ok", "_model": model}

    monkeypatch.setattr(A, "QUESTIONS_PATH", q)
    monkeypatch.setattr(A, "json_chat", fake_judge)
    monkeypatch.setattr(A, "EVAL_JUDGE_MODEL", "qwen/qwen3.8-27b")
    A.rejudge(cache)
    row = json.loads(cache.read_text())
    assert "supply chain risk suppliers Asia" in seen["prompt"]           # source text re-read from DB
    assert seen["kw"]["max_tokens"] == A.EVAL_JUDGE_MAX_TOKENS
    assert row["judge_model"] == "qwen/qwen3.8-27b" and row["answer"].endswith("[1].")
    assert row["sources"][0]["cited"] is True and row["scores"]["cited"] == 1.0
    assert "content" not in row["sources"][0]                              # cache stays small
    A.rejudge(cache)                                                       # already consistent -> no calls
    assert "MIXED" not in A.summarize(cache, "t")


def test_summary_flags_mixed_judges(tmp_path):
    import evals.answer_eval as A
    base = {"type": "single", "question": "q", "answer": "a", "sources": [], "judge": {"notes": ""},
            "scores": {"faithfulness": 1.0, "fully_faithful": 1.0, "correctness": 1.0, "cited": 1.0,
                       "false_refusal": 0.0}, "model": "m", "usage": {"input_tokens": 1, "output_tokens": 1},
            "timings_ms": {"total_ms": 1000, "llm_ms": 500}}
    cache = tmp_path / "a.jsonl"
    cache.write_text("\n".join(json.dumps({**base, "id": f"s{i}", "judge_model": j})
                               for i, j in enumerate(["qwen", "gpt-oss-20b"])) + "\n")
    assert "MIXED: run --rejudge" in A.summarize(cache, "t")


def test_bad_json_twice_skips_question_instead_of_crashing(eval_db, monkeypatch):
    import evals.answer_eval as A
    from evals.common import BadJSONError
    from test_day2 import FakeEmbedder, FakeReranker
    q = eval_db / "questions.jsonl"
    q.write_text("\n".join(json.dumps({"id": i, "type": "single", "question": "Dell?", "reference_answer": "x",
                                       "gold_chunks": [], "gold_sections": [], "tickers": []}) for i in ("s1", "s2")) + "\n")
    monkeypatch.setattr(A, "QUESTIONS_PATH", q)
    monkeypatch.setattr(A, "pace", lambda: None)
    monkeypatch.setattr(A, "embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(A, "reranker", lambda: FakeReranker())
    monkeypatch.setattr(A, "answer", lambda *a, **k: {"answer": "x [1]", "model": "m", "usage": None,
        "timings_ms": {"total_ms": 1, "llm_ms": 1}, "sources": [{"n": 1, "cited": True, "chunk_id": "c", "label": "l", "content": "t"}]})
    calls = []

    def flaky(system, prompt, model, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise BadJSONError("bad")
        return {"claims_total": 1, "claims_supported": 1, "correctness": "correct", "refused": False, "_model": model}

    monkeypatch.setattr(A, "json_chat", flaky)
    cache = eval_db / "answers.jsonl"
    A.run(cache, limit=None, k=4)
    assert [json.loads(l)["id"] for l in cache.read_text().splitlines()] == ["s2"]   # s1 skipped, s2 done
    A.run(cache, limit=None, k=4)                                                    # next run retries s1
    assert sorted(json.loads(l)["id"] for l in cache.read_text().splitlines()) == ["s1", "s2"]


def test_rejudge_rechecks_citations_without_llm_calls(tmp_path, monkeypatch):
    """Answers already scored by the current judge still get their citations re-checked."""
    import evals.answer_eval as A
    q = tmp_path / "questions.jsonl"
    q.write_text(json.dumps({"id": "s1", "type": "single", "question": "q", "reference_answer": "r",
                             "gold_chunks": [], "gold_sections": [], "tickers": []}) + "\n")
    cache = tmp_path / "answers.jsonl"
    cache.write_text(json.dumps({
        "id": "s1", "type": "single", "question": "q", "answer": "Risk\u3010 3\u2020L13-L17\u3011 .",
        "sources": [{"n": i, "chunk_id": f"c{i}", "label": "l", "cited": False} for i in (1, 2, 3)],
        "judge": {}, "judge_model": "qwen", "model": "m",
        "scores": {"faithfulness": 1.0, "fully_faithful": 1.0, "correctness": 1.0, "cited": 0.0, "false_refusal": 0.0},
        "usage": None, "timings_ms": {"total_ms": 1, "llm_ms": 1}}) + "\n")
    monkeypatch.setattr(A, "QUESTIONS_PATH", q)
    monkeypatch.setattr(A, "EVAL_JUDGE_MODEL", "qwen")
    monkeypatch.setattr(A, "json_chat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no LLM call expected")))
    monkeypatch.setattr(A, "connect", lambda: (_ for _ in ()).throw(AssertionError("no DB needed")))
    A.rejudge(cache)
    row = json.loads(cache.read_text())
    assert row["answer"] == "Risk[3] ." and row["scores"]["cited"] == 1.0
    assert [s["cited"] for s in row["sources"]] == [False, False, True]


def test_run_types_filter(tmp_path, monkeypatch):
    import evals.answer_eval as A
    q = tmp_path / "questions.jsonl"
    q.write_text("\n".join(json.dumps({"id": i, "type": t, "question": "q", "reference_answer": "r",
                                       "gold_chunks": [], "gold_sections": [], "tickers": []})
                           for i, t in [("u1", "unanswerable"), ("s1", "single"), ("c1", "compare"), ("c2", "compare")]) + "\n")
    asked = []
    monkeypatch.setattr(A, "QUESTIONS_PATH", q)
    monkeypatch.setattr(A, "pace", lambda: None)
    monkeypatch.setattr(A, "embedder", lambda: None)
    monkeypatch.setattr(A, "reranker", lambda: None)
    monkeypatch.setattr(A, "answer", lambda question, **k: asked.append(question) or {
        "answer": "a [1]", "model": "m", "usage": None, "timings_ms": {"total_ms": 1, "llm_ms": 1},
        "sources": [{"n": 1, "cited": True, "chunk_id": "c", "label": "l", "content": "t"}]})
    monkeypatch.setattr(A, "json_chat", lambda *a, **k: {"claims_total": 1, "claims_supported": 1,
                                                         "correctness": "correct", "refused": False})
    cache = tmp_path / "a.jsonl"
    A.run(cache, limit=1, k=4, types=["compare"])
    assert [json.loads(l)["id"] for l in cache.read_text().splitlines()] == ["c1"]


def test_reasoning_effort_override(monkeypatch):
    import app.llm as L
    sent = []

    class FakeCompletions:
        def create(self, **kwargs):
            sent.append(dict(kwargs))
            return "ok"

    class FakeClient:
        chat = type("C", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(L, "LLM_REASONING_EFFORT", "low")
    monkeypatch.setattr(L, "client", lambda max_retries=4, provider="groq": FakeClient())
    monkeypatch.setattr(L, "_NO_REASONING_EFFORT", set())
    msgs = [{"role": "user", "content": "hi"}]
    L._complete(msgs, "m", 0.0)
    L._complete(msgs, "m", 0.0, reasoning_effort="none")
    L._complete(msgs, "m", 0.0, reasoning_effort="")
    assert [s.get("reasoning_effort") for s in sent] == ["low", "none", None]


def test_judge_turns_reasoning_off(monkeypatch):
    import evals.answer_eval as A
    seen = {}
    monkeypatch.setattr(A, "json_chat", lambda *a, **k: seen.update(k) or {"claims_total": 0})
    A.judge({"question": "q", "reference_answer": "r", "type": "compare"},
            {"answer": "a", "sources": [{"n": 1, "label": "l", "content": "c"}]})
    assert seen["reasoning_effort"] == A.EVAL_JUDGE_REASONING_EFFORT == "none"
    assert seen["max_tokens"] == A.EVAL_JUDGE_MAX_TOKENS
