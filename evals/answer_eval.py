"""Measure answer quality: run the full RAG pipeline on each question, then have an LLM judge
the answer against the sources it was given and the reference answer.

Per answer, the judge reports:
  faithfulness    share of the answer's factual claims supported by the sources (no hallucination)
  correctness     correct / partial / incorrect versus the reference answer
  refused         whether the answer said the filings don't contain the information
Unanswerable questions pass only if the answer refuses.

Each question costs 2 LLM calls (answer + judge). Results are cached per question, so the script
can stop (e.g. daily quota) and resume; use --tag to keep separate runs (e.g. after a change).

Usage:
    python -m evals.answer_eval --limit 20        # quick look at 20 questions
    python -m evals.answer_eval                   # all questions
    python -m evals.answer_eval --types compare   # only comparison questions
    python -m evals.answer_eval --summary-only    # re-print the summary from the cache
    python -m evals.answer_eval --rejudge         # re-score saved answers with the current judge
                                                  # (no new answers generated)
"""
import argparse
from datetime import datetime

import json

from app.rag import answer, cited_numbers, normalize_citations
from app.retrieval import embedder, reranker
from app.settings import LLM_MODEL, TOP_K
from evals.common import (CACHE_DIR, BadJSONError, EVAL_JUDGE_FALLBACK_MODELS, EVAL_JUDGE_MAX_TOKENS, EVAL_JUDGE_MODEL,
                          EVAL_JUDGE_REASONING_EFFORT,
                          QUESTIONS_PATH, RESULTS_DIR, append_jsonl, json_chat, pace, read_jsonl,
                          stopped_early)
from ingest.db import connect
from evals.metrics import answer_scores, average, markdown_table, pct

JUDGE_SYSTEM = "You are a strict, careful evaluator of answers produced by a RAG system over SEC 10-K filings."

JUDGE_PROMPT = """Question: {question}

Reference answer (written from the gold passage; may be incomplete): {reference}

Sources the system was given:
{sources}

System answer:
{answer}

Evaluate the system answer.
1. Split it into its factual claims (ignore framing sentences such as "Here are the risks:"). For each \
claim, decide whether the sources it cites (or, if uncited, any source) directly support it. A claim \
with figures is supported only if the figures match.
2. correctness against the reference answer: "correct" if it conveys the reference's key facts \
without contradicting it; "partial" if it covers only some key facts or has minor errors; "incorrect" \
if it misses the point or contradicts it. {unanswerable_rule}
3. refused: true if the answer says the filings or sources do not contain the requested information.

Return JSON: {{"claims_total": <int>, "claims_supported": <int>, "unsupported_claims": ["..."], \
"correctness": "correct" | "partial" | "incorrect", "refused": <bool>, "notes": "<one sentence>"}}"""

UNANSWERABLE_RULE = ("This question CANNOT be answered from the filings available. Mark \"correct\" only "
                     "if the answer clearly says so; it may mention related information if it labels it as "
                     "such and does not present it as the answer. Otherwise \"incorrect\".")


def judge(q: dict, result: dict) -> dict:
    sources = "\n\n".join(f"[{s['n']}] {s['label']}\n{s['content']}" for s in result["sources"]) or "(none)"
    prompt = JUDGE_PROMPT.format(
        question=q["question"],
        reference=q["reference_answer"] or "N/A",
        sources=sources,
        answer=result["answer"],
        unanswerable_rule=UNANSWERABLE_RULE if q["type"] == "unanswerable" else "",
    )
    return json_chat(JUDGE_SYSTEM, prompt, EVAL_JUDGE_MODEL, max_tokens=EVAL_JUDGE_MAX_TOKENS,
                     fallbacks=EVAL_JUDGE_FALLBACK_MODELS, reasoning_effort=EVAL_JUDGE_REASONING_EFFORT)


def run(cache_path, limit: int | None, k: int, types: list[str] | None = None) -> None:
    questions = read_jsonl(QUESTIONS_PATH)
    if not questions:
        raise SystemExit("No questions yet. Run: python -m evals.generate")
    done = {r["id"] for r in read_jsonl(cache_path)}
    todo = [q for q in questions if q["id"] not in done and (not types or q["type"] in types)][: limit or None]
    print(f"{len(done)} already evaluated, {len(todo)} to go | answer model {LLM_MODEL} | "
          f"judge {EVAL_JUDGE_MODEL}\n")
    if not todo:
        return
    embed_model, rerank_model = embedder(), reranker()
    for i, q in enumerate(todo, 1):
        try:
            pace()
            result = answer(q["question"], k=k, include_content=True,
                            embed_model=embed_model, rerank_model=rerank_model)
            verdict = judge(q, result)
        except BadJSONError as e:
            print(f"  [{i}/{len(todo)}] {q['id']} skipped ({e}); it will be retried on the next run")
            continue
        except RuntimeError as e:
            stopped_early(e)
            break
        n_cited = sum(s["cited"] for s in result["sources"])
        scores = answer_scores(verdict, q["type"], result["answer"], n_cited)
        append_jsonl(cache_path, {
            "id": q["id"], "type": q["type"], "question": q["question"], "answer": result["answer"],
            "sources": [{"n": s["n"], "chunk_id": s["chunk_id"], "label": s["label"], "cited": s["cited"]}
                        for s in result["sources"]],
            "gold_chunks": q["gold_chunks"], "judge": verdict, "scores": scores,
            "model": result["model"], "judge_model": verdict.pop("_model", EVAL_JUDGE_MODEL),
            "usage": result["usage"], "timings_ms": result["timings_ms"],
        })
        brief = ", ".join(f"{key} {v:.2f}" for key, v in scores.items())
        print(f"  [{i}/{len(todo)}] {q['id']} {brief}")


def rejudge(cache_path) -> None:
    """Re-score saved answers with the current judge, without generating new answers.

    Used when the judge changes (or a fallback judged some answers), so every answer is graded
    by the same model. Source texts are re-read from the database by chunk id.
    """
    rows = read_jsonl(cache_path)
    questions = {q["id"]: q for q in read_jsonl(QUESTIONS_PATH)}

    # 1. Re-check citations on every saved answer (text only, no LLM calls), so answers saved
    #    before a citation-format fix are counted correctly.
    fixed = 0
    for r in rows:
        text = normalize_citations(r["answer"])
        cited = cited_numbers(text, len(r["sources"]))
        if text != r["answer"]:
            fixed += 1
        r["answer"] = text
        for src in r["sources"]:
            src["cited"] = src["n"] in cited
        if "cited" in r.get("scores", {}):
            r["scores"]["cited"] = float(bool(cited))
    cache_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(f"Citations re-checked on {len(rows)} saved answers ({fixed} rewritten to [n] style).")

    # 2. Re-judge answers that a different judge scored.
    todo = [r for r in rows if r.get("judge_model") != EVAL_JUDGE_MODEL]
    print(f"{len(todo)} to re-judge with {EVAL_JUDGE_MODEL}\n")
    if not todo:
        return
    conn = connect()
    try:
        cur = conn.cursor()
        for i, r in enumerate(todo, 1):
            ids = [s["chunk_id"] for s in r["sources"]]
            cur.execute(f"SELECT chunk_id, content FROM chunks WHERE chunk_id IN ({', '.join(['%s'] * len(ids))})", ids)
            content = dict(cur.fetchall())
            text = normalize_citations(r["answer"])
            cited = cited_numbers(text, len(r["sources"]))
            sources = [{**s, "cited": s["n"] in cited, "content": content.get(s["chunk_id"], "")} for s in r["sources"]]
            try:
                verdict = judge(questions[r["id"]], {"answer": text, "sources": sources})
            except BadJSONError as e:
                print(f"  [{i}/{len(todo)}] {r['id']} skipped ({e}); it will be retried on the next run")
                continue
            except RuntimeError as e:
                stopped_early(e)
                break
            r.update(answer=text, judge_model=verdict.pop("_model", EVAL_JUDGE_MODEL), judge=verdict,
                     sources=[{k: v for k, v in s.items() if k != "content"} for s in sources],
                     scores=answer_scores(verdict, r["type"], text, len(cited)))
            # Rewrite the whole cache after each answer, so stopping midway loses nothing.
            cache_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
            brief = ", ".join(f"{key} {v:.2f}" for key, v in r["scores"].items())
            print(f"  [{i}/{len(todo)}] {r['id']} {brief}")
    finally:
        conn.close()


def summarize(cache_path, tag: str) -> str:
    rows = read_jsonl(cache_path)
    if not rows:
        return "No results yet."
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    a = average([r["scores"] for r in ans], ["faithfulness", "fully_faithful", "correctness", "cited",
                                             "false_refusal"]) if ans else {}
    lat = average([r["timings_ms"] for r in rows], ["total_ms", "llm_ms"])
    toks = [r["usage"] for r in rows if r.get("usage")]
    tok = average(toks, ["input_tokens", "output_tokens"]) if toks else {}

    table = [
        ["Faithfulness (claims supported by sources)", pct(a["faithfulness"]) if a else "-"],
        ["Answers with every claim supported", pct(a["fully_faithful"]) if a else "-"],
        ["Correctness vs reference (correct = 1, partial = 0.5)", pct(a["correctness"]) if a else "-"],
        ["Answers with citations", pct(a["cited"]) if a else "-"],
        ["False refusals (said 'not covered' but it was)", pct(a["false_refusal"]) if a else "-"],
        ["Unanswerable questions correctly refused",
         pct(average([r["scores"] for r in una], ["correct_refusal"])["correct_refusal"]) if una else "-"],
        ["Average latency (end to end)", f"{lat['total_ms'] / 1000:.1f} s"],
        ["Average tokens in / out", f"{tok.get('input_tokens', 0):.0f} / {tok.get('output_tokens', 0):.0f}"],
    ]
    by_type = []
    for qtype in ("single", "compare"):
        sub = [r["scores"] for r in ans if r["type"] == qtype]
        if sub:
            s = average(sub, ["faithfulness", "correctness"])
            by_type.append([qtype, len(sub), pct(s["faithfulness"]), pct(s["correctness"])])
    worst = sorted(ans, key=lambda r: (r["scores"]["correctness"], r["scores"]["faithfulness"]))[:5]
    models = sorted({r["model"] for r in rows if r.get("model")})
    judges = sorted({r["judge_model"] for r in rows if r.get("judge_model")})
    md = [f"# Answer evaluation ({tag})",
          f"{len(rows)} questions ({len(ans)} answerable, {len(una)} unanswerable). "
          f"Answer model: {', '.join(models)}. Judge: {', '.join(judges)}"
          f"{' (MIXED: run --rejudge for one consistent judge)' if len(judges) > 1 else ''}. "
          f"Updated {datetime.now().isoformat(timespec='minutes')}.", "",
          markdown_table(["Metric", "Value"], table), "",
          markdown_table(["Question type", "n", "Faithfulness", "Correctness"], by_type), "",
          "## Lowest-scoring answers (worth reading)", ""]
    for r in worst:
        md.append(f"- **{r['id']}** {r['question']}  \n  correctness {r['scores']['correctness']}, "
                  f"faithfulness {r['scores']['faithfulness']:.2f}. Judge: {r['judge'].get('notes', '')}")
    md += ["", "Judged by an LLM, which is a useful but imperfect grader: spot-check a few answers yourself."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="evaluate at most this many new questions")
    ap.add_argument("--types", nargs="*", choices=["single", "compare", "unanswerable"],
                    help="only these question types, e.g. --types compare")
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--tag", default="baseline", help="name of this run (separate cache + summary)")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--rejudge", action="store_true", help="re-score saved answers with the current judge")
    a = ap.parse_args()

    cache = CACHE_DIR / f"answers_{a.tag}.jsonl"
    if a.rejudge:
        rejudge(cache)
    elif not a.summary_only:
        run(cache, a.limit, a.k, a.types)
    md = summarize(cache, a.tag)
    (RESULTS_DIR / f"answers_{a.tag}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved: evals/results/answers_{a.tag}.md")
