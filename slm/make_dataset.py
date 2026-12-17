"""Build the training set for the small language model (SLM): distillation from the big model.

The SLM learns to do what the app's LLM does for single-company questions: read numbered 10-K
sources and write a concise answer that cites them as [n], or say the sources don't cover it.

Two stages:
  1. teach   The teacher LLM (gpt-oss-120b) reads passages a few at a time and, for each, writes
             an analyst question plus an answer that cites the passage as [S]. Paced and resumable
             (Groq free tier); saved to slm/data/pairs.jsonl.
  2. build   No LLM calls. For each pair, run the app's own retrieval so the training prompt looks
             exactly like a real one (4 sources, the passage among them), replace [S] with that
             passage's number, and add ~10% "not covered" examples (sources from another company).
             Writes slm/data/train.jsonl and val.jsonl in chat format, ready for fine-tuning.

Passages used by the evaluation set (and their neighbours) are never used, so Day 5's comparison
on the evaluation set stays fair.

Usage:
    python -m slm.make_dataset --target 500     # stage 1 (resumable; run again to continue)
    python -m slm.make_dataset --build          # stage 2
    python -m slm.make_dataset --stats
"""

import argparse
import json
import os
import random
import re
import sys

from app.companies import detect_tickers
from app.rag import SYSTEM_PROMPT, build_user_prompt
from app.settings import LLM_FALLBACK_MODELS, LLM_MODEL, TOP_K
from evals.common import (
    QUESTIONS_PATH,
    BadJSONError,
    append_jsonl,
    company_name,
    json_chat,
    read_jsonl,
    stopped_early,
)
from ingest.config import ROOT
from ingest.db import connect

DATA_DIR = ROOT / "slm" / "data"
PAIRS_PATH = DATA_DIR / "pairs.jsonl"
SKIPPED_PATH = DATA_DIR / "skipped.txt"
TRAIN_PATH, VAL_PATH = DATA_DIR / "train.jsonl", DATA_DIR / "val.jsonl"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_MODEL = os.getenv("SLM_TEACHER_MODEL") or LLM_MODEL
TEACHER_FALLBACKS = [
    m.strip()
    for m in os.getenv("SLM_TEACHER_FALLBACK_MODELS", "").split(",")
    if m.strip()
] or LLM_FALLBACK_MODELS
SEED = "slm-train-v1"
MIN_CHARS = 1500
ITEMS = ("1", "1A", "7")  # business, risk factors, MD&A: where analyst questions live
REFUSAL = "The provided 10-K sources don't contain this information."
REFUSAL_SHARE = 0.10
VAL_SHARE = 0.10

SYSTEM = "You create training data for a financial research assistant that answers from SEC 10-K excerpts."

TEACH_PROMPT = """For each numbered excerpt, write a question and an answer.

question: one question a financial analyst might ask that this excerpt answers well.
- Name the company using its common name (e.g. "Apple", not "AAPL").
- Paraphrase; don't copy distinctive phrases. Don't mention "excerpt", "section" or "Item".
- Vary the style across excerpts: specific figures, lists of risks, explanations of drivers, "how" and "why".

answer: answer the question using ONLY that excerpt.
- Cite every factual claim with [S] right after it, e.g. "Revenue grew 6% [S]."
- Quote figures, dates and percentages exactly as written.
- Lead with the direct answer, then the key supporting points (short bullets are fine).
- 60 to 180 words. No preamble, no closing summary, no mention of "excerpt" or "source".

Skip excerpts that are boilerplate, legal cross-references, tables of contents or too fragmentary.

Return JSON: {{"items": [{{"excerpt": 1, "question": "...", "answer": "..."}}, {{"excerpt": 2, "skip": true}}, ...]}}

{excerpts}"""

COLS = "chunk_id, ticker, fiscal_year, item, section_title, content"


# --- which passages may be used -------------------------------------------------------------------
def neighbours(chunk_id: str) -> set[str]:
    """A chunk and the chunks right before and after it (they overlap in text)."""
    m = re.match(r"^(.*)_(\d{4})$", chunk_id)
    if not m:
        return {chunk_id}
    prefix, idx = m.group(1), int(m.group(2))
    return {f"{prefix}_{i:04d}" for i in (idx - 1, idx, idx + 1) if i >= 0}


def excluded_chunks() -> set[str]:
    """Evaluation passages and their neighbours, plus passages already used or skipped."""
    out: set[str] = set()
    for q in read_jsonl(QUESTIONS_PATH):
        for cid in q["gold_chunks"]:
            out |= neighbours(cid)
    out |= {p["chunk_id"] for p in read_jsonl(PAIRS_PATH)}
    if SKIPPED_PATH.exists():
        out |= {line.strip() for line in SKIPPED_PATH.open() if line.strip()}
    return out


def sample_passages(cur, n: int, exclude: set[str]) -> list[tuple]:
    """Up to n passages spread evenly over companies (round-robin), reproducible order."""
    placeholders = ", ".join(["%s"] * len(ITEMS))
    cur.execute(
        f"""SELECT {COLS} FROM chunks WHERE item IN ({placeholders}) AND length(content) >= %s
                    ORDER BY ticker, md5(chunk_id || %s)""",
        list(ITEMS) + [MIN_CHARS, SEED],
    )
    by_ticker: dict[str, list[tuple]] = {}
    for row in cur.fetchall():
        if row[0] not in exclude:
            by_ticker.setdefault(row[1], []).append(row)
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by_ticker.values()):
        out += [v[i] for v in by_ticker.values() if i < len(v)]
        i += 1
    return out[:n]


# --- stage 1: teacher writes question + cited answer ---------------------------------------------------
def valid_pair(row: tuple, item: dict) -> bool:
    q, a = (item.get("question") or "").strip(), (item.get("answer") or "").strip()
    return (
        bool(q)
        and "[S]" in a
        and 30 <= len(a.split()) <= 260
        and row[1] in detect_tickers(q)
    )  # the question names this company


def teach(target: int, batch: int) -> None:
    have = len(read_jsonl(PAIRS_PATH))
    print(
        f"{have} training pairs so far, target {target} | teacher {TEACHER_MODEL} "
        f"(fallbacks: {TEACHER_FALLBACKS or 'none'})\n"
    )
    if have >= target:
        return
    conn = connect()
    try:
        cur = conn.cursor()
        # Over-sample: the teacher skips some passages and some answers fail the checks.
        passages = sample_passages(
            cur, int((target - have) * 1.3) + batch, excluded_chunks()
        )
    finally:
        conn.close()
    for start in range(0, len(passages), batch):
        if have >= target:
            break
        rows = passages[start : start + batch]
        text = "\n\n".join(
            f"[{i}] {company_name(r[1])} ({r[1]}) 10-K FY{r[2]}, Item {r[3]}: {r[4]}\n{r[5]}"
            for i, r in enumerate(rows, 1)
        )
        try:
            reply = json_chat(
                SYSTEM,
                TEACH_PROMPT.format(excerpts=text),
                TEACHER_MODEL,
                fallbacks=TEACHER_FALLBACKS,
            )
        except BadJSONError as e:
            print(f"  batch skipped ({e})")
            continue
        except RuntimeError as e:
            stopped_early(e)
            break
        teacher = reply.pop("_model", TEACHER_MODEL)
        answered = set()
        items = reply.get("items") or []
        if isinstance(items, dict):  # model returned one object instead of a list
            items = [items]
        elif not isinstance(items, list):  # model returned a string or something else
            print(f"  batch skipped (items was {type(items).__name__})")
            continue
        for item in items:
            if have >= target:
                break
            if isinstance(item, str):  # e.g. '{"excerpt": 2, ...}' as a string
                try:
                    item = json.loads(item)
                except json.JSONDecodeError:
                    continue
            if not isinstance(item, dict):
                continue
            n = item.get("excerpt")
            if isinstance(n, str) and n.strip().isdigit():  # "3" -> 3
                n = int(n.strip())
            if not isinstance(n, int) or not 1 <= n <= len(rows) or n in answered:
                continue
            answered.add(n)
            row = rows[n - 1]
            if item.get("skip") or not valid_pair(row, item):
                with SKIPPED_PATH.open("a") as f:
                    f.write(row[0] + "\n")
                continue
            have += 1
            append_jsonl(
                PAIRS_PATH,
                {
                    "chunk_id": row[0],
                    "ticker": row[1],
                    "question": item["question"].strip(),
                    "answer": item["answer"].strip(),
                    "teacher": teacher,
                },
            )
            print(f"  [{have}/{target}] {row[1]:5} {item['question'][:90]}")
    print(f"\n{have} pairs saved to {PAIRS_PATH}")


# --- stage 2: assemble chat-format examples -----------------------------------------------------------
def to_example(question: str, chunks: list, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, chunks)},
            {"role": "assistant", "content": answer},
        ]
    }


def build(k: int = TOP_K, seed: int = 7, embed_model=None, rerank_model=None) -> dict:
    """Retrieve sources for each pair exactly as the app would, then write train/val files."""
    from app.retrieval import Chunk, embedder, reranker, retrieve

    pairs = read_jsonl(PAIRS_PATH)
    if not pairs:
        raise SystemExit("No pairs yet. Run: python -m slm.make_dataset --target 500")
    embed_model, rerank_model = embed_model or embedder(), rerank_model or reranker()
    rng = random.Random(seed)
    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT DISTINCT ticker FROM chunks")
        all_tickers = sorted(r[0] for r in cur.fetchall())
        examples, stats = [], {
            "pairs": len(pairs),
            "gold_retrieved": 0,
            "gold_inserted": 0,
            "refusals": 0,
        }
        for i, p in enumerate(pairs, 1):
            r = retrieve(
                p["question"],
                k=k,
                tickers=[p["ticker"]],
                embed_model=embed_model,
                rerank_model=rerank_model,
            )
            chunks = list(r.chunks)
            ids = [c.chunk_id for c in chunks]
            if p["chunk_id"] in ids:
                stats["gold_retrieved"] += 1
            else:
                # Make sure the passage the answer cites is present; put it where retrieval would rank it.
                cur.execute(
                    f"SELECT chunk_id, ticker, fiscal_year, item, section_title, source_url, content "
                    f"FROM chunks WHERE chunk_id = %s",
                    [p["chunk_id"]],
                )
                row = cur.fetchone()
                if not row:
                    continue
                chunks = chunks[: k - 1]
                chunks.insert(rng.randrange(len(chunks) + 1), Chunk(*row))
                stats["gold_inserted"] += 1
            pos = [c.chunk_id for c in chunks].index(p["chunk_id"]) + 1
            examples.append(
                to_example(
                    p["question"], chunks, p["answer"].replace("[S]", f"[{pos}]")
                )
            )

            # Refusal example: the same question, but only another company's sources.
            if rng.random() < REFUSAL_SHARE:
                other = rng.choice([t for t in all_tickers if t != p["ticker"]])
                wrong = retrieve(
                    p["question"],
                    k=k,
                    tickers=[other],
                    embed_model=embed_model,
                    rerank_model=rerank_model,
                ).chunks
                if wrong:
                    examples.append(to_example(p["question"], wrong, REFUSAL))
                    stats["refusals"] += 1
            if i % 50 == 0:
                print(f"  built {i}/{len(pairs)}")
    finally:
        conn.close()

    rng.shuffle(examples)
    n_val = max(1, int(len(examples) * VAL_SHARE))
    for path, rows in ((VAL_PATH, examples[:n_val]), (TRAIN_PATH, examples[n_val:])):
        path.write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows),
            encoding="utf-8",
        )
    stats.update(train=len(examples) - n_val, val=n_val)
    print(f"\n{stats}\nWrote {TRAIN_PATH} and {VAL_PATH}")
    return stats


def show_stats() -> None:
    pairs = read_jsonl(PAIRS_PATH)
    teachers: dict[str, int] = {}
    for p in pairs:
        teachers[p["teacher"]] = teachers.get(p["teacher"], 0) + 1
    print(
        f"pairs: {len(pairs)} from {len({p['ticker'] for p in pairs})} companies | teachers: {teachers}"
    )
    for path in (TRAIN_PATH, VAL_PATH):
        if path.exists():
            print(f"{path.name}: {len(read_jsonl(path))} examples")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--target",
        type=int,
        default=500,
        help="number of question/answer pairs to collect",
    )
    ap.add_argument("--batch", type=int, default=3, help="passages per teacher call")
    ap.add_argument(
        "--build", action="store_true", help="stage 2: write train/val files"
    )
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    if a.stats:
        show_stats()
    elif a.build:
        build()
    else:
        teach(a.target, a.batch)
        sys.exit(0)
