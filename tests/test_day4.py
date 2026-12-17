"""Day 4 tests: SLM training-data builder (stand-in teacher, test database)."""
import json
import re

import pytest

from test_day3 import eval_db  # noqa: F401  (shared test-database fixture)


def test_neighbours():
    from slm.make_dataset import neighbours
    assert neighbours("AAPL_2026_1A_0012") == {"AAPL_2026_1A_0011", "AAPL_2026_1A_0012", "AAPL_2026_1A_0013"}
    assert neighbours("AAPL_2026_1A_0000") == {"AAPL_2026_1A_0000", "AAPL_2026_1A_0001"}


def _paths(monkeypatch, tmp_path):
    import slm.make_dataset as M
    for name in ("PAIRS_PATH", "SKIPPED_PATH", "TRAIN_PATH", "VAL_PATH"):
        monkeypatch.setattr(M, name, tmp_path / f"{name.lower()}.jsonl")
    monkeypatch.setattr(M, "QUESTIONS_PATH", tmp_path / "questions.jsonl")
    return M


def fake_teacher(system, prompt, model, **kw):
    """Answers every excerpt; excerpt 2 of each batch gets an answer without [S] (must be rejected)."""
    items = []
    for n, name in re.findall(r"^\[(\d+)\] (.+?) \([A-Z]+\) 10-K", prompt, flags=re.M):
        n = int(n)
        answer = " ".join(["word"] * 40) + (" fact [S]." if n != 2 else " no citation.")
        items.append({"excerpt": n, "question": f"What risks does {name} describe?", "answer": answer})
    return {"items": items, "_model": model}


def test_teach_excludes_eval_passages_validates_and_resumes(eval_db, monkeypatch, tmp_path):
    M = _paths(monkeypatch, tmp_path)
    (tmp_path / "questions.jsonl").write_text(json.dumps({"id": "s1", "type": "single", "question": "q",
        "reference_answer": "", "gold_chunks": ["DELL_1A_0"], "gold_sections": [], "tickers": ["DELL"]}) + "\n")
    monkeypatch.setattr(M, "json_chat", fake_teacher)
    M.teach(target=3, batch=3)
    pairs = [json.loads(l) for l in M.PAIRS_PATH.read_text().splitlines()]
    assert len(pairs) == 3
    used = {p["chunk_id"] for p in pairs}
    assert "DELL_1A_0" not in used                                   # evaluation passage never used
    assert all("[S]" in p["answer"] for p in pairs)                  # uncited answers rejected
    skipped = set(M.SKIPPED_PATH.read_text().split())
    assert skipped and not skipped & used
    M.teach(target=5, batch=3)                                       # resumes, no repeats
    pairs = [json.loads(l) for l in M.PAIRS_PATH.read_text().splitlines()]
    assert len({p["chunk_id"] for p in pairs}) == len(pairs) >= 4


def test_build_cites_right_position_and_adds_refusals(eval_db, monkeypatch, tmp_path):
    M = _paths(monkeypatch, tmp_path)
    from test_day2 import FakeEmbedder, FakeReranker
    rows = [{"chunk_id": f"{t}_{i}_0", "ticker": t, "question": f"What risks does {t} describe?",
             "answer": "They face supply risks [S].", "teacher": "m"}
            for t in ("AAPL", "DELL", "MSFT", "NKE") for i in ("1A", "7")]
    M.PAIRS_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(M, "REFUSAL_SHARE", 0.5)
    stats = M.build(k=2, embed_model=FakeEmbedder(), rerank_model=FakeReranker())
    examples = [json.loads(l) for p in (M.TRAIN_PATH, M.VAL_PATH) for l in p.read_text().splitlines()]
    assert stats["refusals"] > 0 and len(examples) == 8 + stats["refusals"]
    assert stats["gold_retrieved"] + stats["gold_inserted"] == 8
    for ex in examples:
        system, user, assistant = (m["content"] for m in ex["messages"])
        assert user.startswith("Question: ") and "Sources:" in user
        if assistant == M.REFUSAL:
            continue
        n = int(re.search(r"\[(\d+)\]", assistant).group(1))
        # the cited source number points at a source from the question's own company
        label = re.search(rf"^\[{n}\] (\S+) 10-K", user, flags=re.M).group(1)
        assert label in assistant or label in user.split("\n")[0]
    assert "[S]" not in "".join(e["messages"][2]["content"] for e in examples)
