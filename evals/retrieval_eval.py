"""Measure retrieval quality on the question set. Uses no LLM calls, so it's free and repeatable.

Compares four retrieval setups on the same questions:
  vector         embedding search only
  keyword        Postgres full-text search only
  hybrid         both, merged with Reciprocal Rank Fusion
  hybrid_rerank  hybrid + cross-encoder reranker (what the app uses)

Usage:
    python -m evals.retrieval_eval                      # all four modes
    python -m evals.retrieval_eval --modes hybrid_rerank --candidates 15   # try a faster reranker setting
"""
import argparse
import json
import time
from datetime import datetime

from app.retrieval import MODES, embedder, reranker, retrieve
from app.settings import CANDIDATES_PER_SEARCH, TOP_K
from evals.common import QUESTIONS_PATH, RESULTS_DIR, read_jsonl
from evals.metrics import average, markdown_table, pct, retrieval_metrics

def metric_keys(ks: tuple[int, ...]) -> list[str]:
    return [f"hit@{k}" for k in ks] + ["mrr", "gold_recall", "section_hit", "company_cover", "candidate_recall"]


def evaluate(modes: list[str], candidates: int, k: int) -> dict:
    ks = tuple(sorted({1, 3, k} & set(range(1, k + 1))))   # e.g. (1, 3, 6); (1, 2) when k = 2
    keys = metric_keys(ks)
    questions = [q for q in read_jsonl(QUESTIONS_PATH) if q["type"] != "unanswerable"]
    if not questions:
        raise SystemExit("No questions yet. Run: python -m evals.generate")
    embed_model, rerank_model = embedder(), reranker()   # load once, outside the timings
    print(f"{len(questions)} answerable questions | top {k} | {candidates} candidates per search\n")

    report = {"created": datetime.now().isoformat(timespec="seconds"), "k": k, "ks": list(ks),
              "candidates": candidates, "n_questions": len(questions), "modes": {}}
    for mode in modes:
        rows = []
        for q in questions:
            t0 = time.perf_counter()
            r = retrieve(q["question"], k=k, mode=mode, candidates=candidates,
                         embed_model=embed_model, rerank_model=rerank_model)
            ms = (time.perf_counter() - t0) * 1000
            m = retrieval_metrics([(c.chunk_id, c.ticker, c.item) for c in r.chunks], q["gold_chunks"],
                                  [tuple(s) for s in q["gold_sections"]], r.candidate_ids, ks=ks)
            m["detected_companies"] = float(set(q["tickers"]) <= set(r.tickers))
            rows.append({"id": q["id"], "type": q["type"], "ms": ms, **m,
                         "retrieved": [c.chunk_id for c in r.chunks]})
        summary = {"all": average(rows, keys + ["detected_companies", "ms"])}
        for qtype in ("single", "compare"):
            subset = [r for r in rows if r["type"] == qtype]
            if subset:
                summary[qtype] = average(subset, keys + ["ms"])
        report["modes"][mode] = {"summary": summary, "questions": rows}
        s = summary["all"]
        print(f"{mode:14} hit@1 {pct(s['hit@1']):>4}  hit@{k} {pct(s[f'hit@{k}']):>4}  "
              f"MRR {s['mrr']:.2f}  section {pct(s['section_hit']):>4}  {s['ms']:.0f} ms/q")
    return report


def write_summary(report: dict) -> str:
    k, ks = report["k"], report["ks"]
    headers = ["Mode"] + [f"Hit@{x}" for x in ks] + ["MRR", "Section hit", "Compare: both gold",
                                                    "Reranker ceiling", "ms / query"]
    rows = []
    for mode, data in report["modes"].items():
        a = data["summary"]["all"]
        comp = data["summary"].get("compare", {})
        rows.append([f"`{mode}`"] + [pct(a[f"hit@{x}"]) for x in ks] +
                    [f"{a['mrr']:.2f}", pct(a["section_hit"]), pct(comp["gold_recall"]) if comp else "-",
                     pct(a["candidate_recall"]), f"{a['ms']:.0f}"])
    md = [f"# Retrieval evaluation",
          f"{report['n_questions']} answerable questions, top {k} passages, {report['candidates']} "
          f"candidates per search. Run {report['created']}.", "",
          markdown_table(headers, rows), "",
          "- **Hit@k**: the exact passage the question was written from is in the top k.",
          "- **MRR**: mean of 1/rank of that passage (1.0 = always first).",
          "- **Section hit**: a passage from the right company and section is in the top k "
          "(neighbouring passages often contain the same facts).",
          "- **Compare: both gold**: share of the two gold passages found for comparison questions.",
          "- **Reranker ceiling**: how often the gold passage was among the candidates at all; "
          "the reranker can't do better than this."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="*", default=list(MODES), choices=MODES)
    ap.add_argument("--candidates", type=int, default=CANDIDATES_PER_SEARCH)
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. 'c15'")
    a = ap.parse_args()

    report = evaluate(a.modes, a.candidates, a.k)
    suffix = f"_{a.tag}" if a.tag else ""
    (RESULTS_DIR / f"retrieval{suffix}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = write_summary(report)
    (RESULTS_DIR / f"retrieval{suffix}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved: evals/results/retrieval{suffix}.md (summary) and .json (per question)")
