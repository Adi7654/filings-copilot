"""Pure metric functions (no database, no LLM), so they are easy to test."""
from statistics import mean


def first_gold_rank(retrieved_ids: list[str], gold_ids: list[str]) -> int | None:
    """1-based rank of the first gold chunk in the retrieved list, or None if absent."""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in gold_ids:
            return rank
    return None


def retrieval_metrics(retrieved: list[tuple[str, str, str]], gold_ids: list[str],
                      gold_sections: list[tuple[str, str]], candidate_ids: list[str],
                      ks: tuple[int, ...] = (1, 3, 6)) -> dict:
    """Metrics for one question.

    retrieved: (chunk_id, ticker, item) in rank order. gold_sections: (ticker, item) pairs.
    - hit@k:          a gold chunk is in the top k (exact passage found)
    - mrr:            1 / rank of the first gold chunk (0 if not found)
    - gold_recall:    share of gold chunks in the top results (comparison questions have 2)
    - section_hit:    a retrieved chunk comes from the gold company + section (neighbouring
                      chunks often hold the same facts, so this is the lenient version)
    - company_cover:  every gold company appears in the results
    - candidate_recall: share of gold chunks among everything the reranker chose from (its ceiling)
    """
    ids = [r[0] for r in retrieved]
    rank = first_gold_rank(ids, gold_ids)
    sections = {(r[1], r[2]) for r in retrieved}
    tickers = {r[1] for r in retrieved}
    gold_set = set(gold_ids)
    out = {f"hit@{k}": float(rank is not None and rank <= k) for k in ks}
    out["mrr"] = 1.0 / rank if rank else 0.0
    out["gold_recall"] = len(gold_set & set(ids)) / len(gold_set) if gold_set else 0.0
    out["section_hit"] = float(any(tuple(s) in sections for s in gold_sections))
    out["company_cover"] = float({s[0] for s in gold_sections} <= tickers)
    out["candidate_recall"] = len(gold_set & set(candidate_ids)) / len(gold_set) if gold_set else 0.0
    return out


def average(rows: list[dict], keys: list[str]) -> dict:
    return {k: mean(r[k] for r in rows) if rows else 0.0 for k in keys}


CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def answer_scores(judge: dict, qtype: str, answer: str, n_cited: int) -> dict:
    """Turn the judge's JSON into numbers for one answer."""
    total = int(judge.get("claims_total") or 0)
    supported = min(int(judge.get("claims_supported") or 0), total)
    refused = bool(judge.get("refused"))
    correctness = CORRECTNESS_SCORE.get(str(judge.get("correctness", "")).lower(), 0.0)
    if qtype == "unanswerable":
        return {"correct_refusal": float(refused), "correctness": correctness}
    return {
        "faithfulness": supported / total if total else (1.0 if refused else 0.0),
        "fully_faithful": float(total > 0 and supported == total),
        "correctness": correctness,
        "cited": float(n_cited > 0),
        "false_refusal": float(refused and correctness == 0.0),
    }


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def markdown_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
