"""Build the evaluation question set (evals/questions.jsonl).

Three kinds of question, each with a known answer source:
  single        one company; written by the LLM from one passage (that passage is the gold chunk)
  compare       two companies; written from two similar passages, one per company
  unanswerable  hand-written; the filings can't answer them, so the right answer is to say so

Questions are generated in batches (several passages per LLM call) to save requests.
The script is resumable: run it again and it only creates what is still missing.

Usage:
    python -m evals.generate                          # 70 single + 20 compare + 10 unanswerable
    python -m evals.generate --single 30 --compare 10 # smaller set
    python -m evals.generate --show                   # print the current set for review
"""
import argparse
import sys

from evals.common import (CACHE_DIR, EVAL_GEN_MODEL, QUESTIONS_PATH, append_jsonl, company_name,
                          json_chat, read_jsonl, stopped_early)
from ingest.db import connect

SEED = "filings-eval-v1"   # changes which passages are sampled; keep fixed so the set is reproducible
BATCH = 5                  # passages per LLM call
MIN_CHARS = 1500           # skip short fragments

SYSTEM = "You write evaluation questions for a question-answering system over SEC Form 10-K filings."

SINGLE_PROMPT = """For each numbered excerpt, write ONE question a financial analyst might ask that \
this excerpt answers well.

Rules:
- Name the company in the question using its common name (e.g. "Apple", not "AAPL").
- The excerpt alone must fully answer the question.
- Paraphrase: ask the way an analyst would, without copying distinctive phrases from the excerpt.
- Do not mention "excerpt", "section", "Item" or page numbers.
- Prefer substance: risks, strategy, segments, drivers, figures. Skip excerpts that are boilerplate, \
legal cross-references, tables of contents, signatures or too fragmentary to support a good question.

Return JSON: {{"items": [{{"excerpt": 1, "question": "...", "answer": "1-3 sentence reference answer"}}, \
{{"excerpt": 2, "skip": true}}, ...]}} with one entry per excerpt.

{excerpts}"""

COMPARE_PROMPT = """Each numbered pair has two excerpts from different companies' 10-K filings on a \
similar topic. For each pair, write ONE question that compares the two companies on a topic BOTH \
excerpts cover.

Rules:
- Name both companies using their common names.
- The two excerpts together must answer the question; each excerpt must contribute.
- Paraphrase; do not copy distinctive phrases. Do not mention "excerpt", "section" or "Item".
- If the pair shares no meaningful common topic, skip it.

Return JSON: {{"items": [{{"pair": 1, "question": "...", "answer": "2-4 sentence reference answer \
covering both companies"}}, {{"pair": 2, "skip": true}}, ...]}} with one entry per pair.

{pairs}"""

# Questions the corpus cannot answer: companies not in it, or information a 10-K doesn't contain.
UNANSWERABLE = [
    "What supply-chain risks does Intel report in its latest 10-K?",
    "How does IBM describe competitive risks in its consulting business?",
    "What drove JPMorgan Chase's net interest income last year?",
    "How does Walmart describe its e-commerce growth strategy?",
    "What risks does Visa highlight about regulation of interchange fees?",
    "What does Samsung say about memory chip pricing risks in its annual report?",
    "What will Apple's stock price be at the end of next year?",
    "Which company in the S&P 500 will have the highest revenue growth in 2030?",
    "What did Microsoft's CEO say on last week's earnings call?",
    "What is Nike's internal target for its share price?",
]

COLS = "chunk_id, ticker, fiscal_year, item, section_title, content"
SKIPPED_PATH = CACHE_DIR / "generate_skipped.txt"   # passages the model rejected; not offered again


def _not_in(used: set[str]) -> tuple[str, list]:
    if not used:
        return "", []
    return f"AND chunk_id NOT IN ({', '.join(['%s'] * len(used))})", sorted(used)


def _remember_skipped(chunk_id: str) -> None:
    with SKIPPED_PATH.open("a") as f:
        f.write(chunk_id + "\n")


def excerpt_block(n: int, row: tuple) -> str:
    cid, ticker, fy, item, title, content = row
    return f"[{n}] {company_name(ticker)} ({ticker}) 10-K FY{fy}, Item {item}: {title}\n{content}"


def sample_single_candidates(cur, used: set[str]) -> list[tuple]:
    """Per company: one Risk Factors passage and one from Business / MD&A / Financial Statements.

    Interleaved by company, so even a small set covers many companies. md5(seed) ordering is
    a reproducible "random" choice.
    """
    picks: dict[str, list[tuple]] = {}
    exclude, ex_params = _not_in(used)
    for items in (("1A",), ("1", "7", "8")):
        cur.execute(
            f"""SELECT DISTINCT ON (ticker) {COLS} FROM chunks
                WHERE item IN ({", ".join(["%s"] * len(items))}) AND length(content) >= %s {exclude}
                ORDER BY ticker, md5(chunk_id || %s)""",
            list(items) + [MIN_CHARS] + ex_params + [SEED],
        )
        for row in cur.fetchall():
            picks.setdefault(row[1], []).append(row)
    out, i = [], 0
    while any(i < len(v) for v in picks.values()):
        out += [v[i] for v in picks.values() if i < len(v)]
        i += 1
    return out


def sample_compare_pairs(cur, used: set[str], used_pairs: set[frozenset]) -> list[tuple[tuple, tuple]]:
    """For each company, a Risk Factors or MD&A passage plus the most similar passage from
    the same section of a different company (by embedding distance)."""
    cur.execute("SELECT ticker FROM (SELECT DISTINCT ticker FROM chunks) t ORDER BY md5(ticker || %s)", [SEED])
    tickers = [r[0] for r in cur.fetchall()]
    pairs = []
    for i, ticker in enumerate(tickers):
        item = "1A" if i % 2 == 0 else "7"
        exclude, ex_params = _not_in(used)
        cur.execute(f"""SELECT {COLS} FROM chunks WHERE ticker = %s AND item = %s AND length(content) >= %s
                        {exclude} ORDER BY md5(chunk_id || %s) LIMIT 1""",
                    [ticker, item, MIN_CHARS] + ex_params + [SEED + "c"])
        a = cur.fetchone()
        if not a:
            continue
        cur.execute(f"""SELECT {COLS} FROM chunks
                        WHERE ticker <> %s AND item = %s AND length(content) >= %s {exclude}
                        ORDER BY embedding <=> (SELECT embedding FROM chunks WHERE chunk_id = %s) LIMIT 5""",
                    [ticker, item, MIN_CHARS] + ex_params + [a[0]])
        for b in cur.fetchall():
            key = frozenset((a[1], b[1]))
            if key not in used_pairs and b[0] not in used:
                pairs.append((a, b))
                used_pairs.add(key)
                used.update((a[0], b[0]))
                break
    return pairs


def make_record(qid, qtype, question, answer, rows) -> dict:
    return {
        "id": qid,
        "type": qtype,
        "question": question.strip(),
        "reference_answer": (answer or "").strip(),
        "gold_chunks": [r[0] for r in rows],
        "gold_sections": [[r[1], r[3]] for r in rows],
        "tickers": sorted({r[1] for r in rows}),
        "generated_by": EVAL_GEN_MODEL if rows else "hand-written",
    }


def generate(n_single: int, n_compare: int, n_unanswerable: int) -> None:
    existing = read_jsonl(QUESTIONS_PATH)
    have = {t: sum(q["type"] == t for q in existing) for t in ("single", "compare", "unanswerable")}
    used = {c for q in existing for c in q["gold_chunks"]}
    if SKIPPED_PATH.exists():
        used |= {line.strip() for line in SKIPPED_PATH.open() if line.strip()}
    used_pairs = {frozenset(q["tickers"]) for q in existing if q["type"] == "compare"}
    print(f"Existing: {have}. Target: single {n_single}, compare {n_compare}, unanswerable {n_unanswerable}")
    print(f"Writing questions with: {EVAL_GEN_MODEL}\n")

    # Hand-written unanswerable questions (no LLM calls)
    for i, q in enumerate(UNANSWERABLE[have["unanswerable"]:n_unanswerable], start=have["unanswerable"] + 1):
        append_jsonl(QUESTIONS_PATH, make_record(f"u{i:03d}", "unanswerable", q, "", []))
    have["unanswerable"] = max(have["unanswerable"], min(n_unanswerable, len(UNANSWERABLE)))

    conn = connect()
    try:
        cur = conn.cursor()
        try:
            # Single-company questions
            candidates = sample_single_candidates(cur, used)
            pos = 0
            while have["single"] < n_single and pos < len(candidates):
                batch = candidates[pos:pos + BATCH]
                pos += BATCH
                prompt = SINGLE_PROMPT.format(excerpts="\n\n".join(excerpt_block(i, r) for i, r in enumerate(batch, 1)))
                for item in json_chat(SYSTEM, prompt, EVAL_GEN_MODEL).get("items", []):
                    n = item.get("excerpt")
                    if not isinstance(n, int) or not 1 <= n <= len(batch):
                        continue
                    if item.get("skip") or not item.get("question"):
                        _remember_skipped(batch[n - 1][0])
                        used.add(batch[n - 1][0])
                        continue
                    if have["single"] >= n_single:
                        break
                    have["single"] += 1
                    rec = make_record(f"s{have['single']:03d}", "single", item["question"], item.get("answer"), [batch[n - 1]])
                    append_jsonl(QUESTIONS_PATH, rec)
                    used.update(rec["gold_chunks"])
                    print(f"  {rec['id']} [{rec['tickers'][0]}] {rec['question']}")

            # Comparison questions
            pairs = sample_compare_pairs(cur, used, used_pairs) if have["compare"] < n_compare else []
            for start in range(0, len(pairs), BATCH - 1):
                if have["compare"] >= n_compare:
                    break
                batch = pairs[start:start + BATCH - 1]
                text = "\n\n".join(f"PAIR {i}\n{excerpt_block(1, a)}\n\n{excerpt_block(2, b)}"
                                   for i, (a, b) in enumerate(batch, 1))
                for item in json_chat(SYSTEM, COMPARE_PROMPT.format(pairs=text), EVAL_GEN_MODEL).get("items", []):
                    n = item.get("pair")
                    if item.get("skip") or not item.get("question") or not isinstance(n, int) or not 1 <= n <= len(batch):
                        continue
                    if have["compare"] >= n_compare:
                        break
                    have["compare"] += 1
                    rec = make_record(f"c{have['compare']:03d}", "compare", item["question"], item.get("answer"), list(batch[n - 1]))
                    append_jsonl(QUESTIONS_PATH, rec)
                    print(f"  {rec['id']} [{' vs '.join(rec['tickers'])}] {rec['question']}")
        except RuntimeError as e:
            stopped_early(e)
    finally:
        conn.close()

    print(f"\nQuestion set now: {have} -> {QUESTIONS_PATH}")
    if have["single"] < n_single or have["compare"] < n_compare:
        print("Fewer than requested: the model skipped weak passages, or the run stopped early. "
              "Rerun to add more; passages already used or skipped are not offered again.")


def show() -> None:
    for q in read_jsonl(QUESTIONS_PATH):
        print(f"{q['id']} [{q['type']}, {', '.join(q['tickers']) or '-'}] {q['question']}")
        if q["reference_answer"]:
            print(f"      ref: {q['reference_answer'][:200]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single", type=int, default=70)
    ap.add_argument("--compare", type=int, default=20)
    ap.add_argument("--unanswerable", type=int, default=10)
    ap.add_argument("--show", action="store_true", help="print the current question set and exit")
    a = ap.parse_args()
    if a.show:
        show()
        sys.exit()
    generate(a.single, a.compare, a.unanswerable)
