# Financial Filings Copilot

A retrieval-augmented (RAG) assistant for financial analysts. Ask a question in plain English and get an answer grounded in SEC 10-K filings, with every claim cited to the company, fiscal year and section it came from.

> **Q:** What supply-chain risks do Apple and Dell report?
>
> **A:** *Apple* relies on single or limited sources for custom components, exposing it to supply and pricing risks [1] … *Dell* relies on single or limited sources for certain critical components [6] … and has purchase obligations totaling $18.8 billion as of January 30, 2026 [4].

![Cited answer from the API](docs/images/day2-answer.png)

## Status

| Day | Scope | Status |
|---|---|---|
| 1 | Ingest 10-Ks from SEC EDGAR, parse into sections, chunk, embed into Postgres + pgvector | ✅ Done |
| 2 | Hybrid retrieval, reranking, cited LLM answers, FastAPI service | ✅ Done |
| 3 | Evaluation set (100 questions), retrieval metrics across 4 modes, LLM-judged answer quality | ✅ Done |
| 4 | Fine-tune a small language model (QLoRA) on LLM-distilled data | Planned |
| 5 | SLM serving + router (simple queries → SLM, complex → LLM), cost/latency benchmarks | Planned |
| 6 | Next.js frontend, Docker Compose, deployment | Planned |
| 7 | Final docs, architecture diagram, demo | Planned |

## Architecture

```
INGEST (Day 1)
EDGAR API ─► raw 10-K HTML ─► section parser ─► paragraph-aware chunks ─► bge-small embeddings ─► Postgres
             (50 companies)   (Items 1, 1A, 7…)   (~350 words, overlap)                            pgvector + full-text

ANSWER (Day 2)
question ─► detect companies ─► per company, topic only:
                                  vector search ──┐
                                  keyword search ─┴─► RRF fusion ─► cross-encoder rerank ─► top 4
                                                     (15 candidates per company)              │
                 cited answer ◄── LLM: Groq gpt-oss-120b (or Gemini), with fallback models ◄──┘

EVALUATE (Day 3)
100 questions (gold passage known) ─► retrieval metrics per mode (no LLM)
                                  └─► full pipeline ─► LLM judge (different model family) ─► faithfulness, correctness
```

## Results

### Evaluation (Day 3)

**Question set:** 100 questions written from sampled passages, so the source passage ("gold") of each is known: 70 single-company, 20 two-company comparisons, 10 unanswerable (companies not in the corpus, or information a 10-K doesn't contain). Reviewed by hand; one ambiguous question rewritten.

**Retrieval** (90 answerable questions, no LLM involved; [full results](evals/results/retrieval.md)):

| Mode | Hit@1 | Hit@4 | MRR | Right company + section in top 4 | ms / query |
|---|---|---|---|---|---|
| Vector only | 66% | 88% | 0.75 | 96% | 135 |
| Keyword only | 39% | 76% | 0.54 | 92% | 139 |
| Hybrid (RRF) | 61% | 83% | 0.71 | 97% | 71 |
| Hybrid + rerank, 30 candidates | 61% | **92%** | 0.75 | 98% | 2,253 |
| **Hybrid + rerank, 15 candidates (used)** | 63% | **92%** | 0.76 | **99%** | **1,243** |

- The reranker is what makes hybrid search pay off: plain RRF fusion is *worse* than vector search alone (83% vs 88% Hit@4) because the weak keyword ranking gets equal weight; reranking lifts it to 92%.
- Reranking 15 instead of 30 candidates per company cut retrieval latency by 45% with the same Hit@4.
- Caveat: questions were written to paraphrase the filings, which penalizes keyword search; analysts typing exact terms ("Value-at-Risk") would favor it more.

**Answers** (39 questions, answered by `openai/gpt-oss-120b`, judged by `qwen/qwen3.8-27b`; [full results](evals/results/answers_baseline.md)):

| Metric | Value |
|---|---|
| Faithfulness (claims supported by the cited sources) | **96%** |
| Correctness vs reference answer | 88% |
| Answers with citations | **100%** |
| False refusals ("not covered" when it was) | **0%** |
| Unanswerable questions correctly refused | 90% |
| Average latency, end to end | 2.4 s |

| Question type | n | Faithfulness | Correctness |
|---|---|---|---|
| Single company | 19 | 98% | **97%** |
| Two-company comparison | 10 | 93% | **70%** |

**Known weakness: comparison questions.** The judge's notes show two failure modes: one company's side left out (with 4 sources, each company gets only 2 passages), and facts attributed to the wrong company or misquoted when passages from two companies sit side by side. Planned fixes: more passages per company for comparisons, and sources grouped by company in the prompt. (10 questions is a small sample: each moves the score 5–10 points.)

### Corpus and latency

**Corpus:** 50 companies' latest 10-K filings across tech, finance, healthcare, consumer, industrials, energy and telecom. 45 parse fully; 5 are partial (one section missing). `GET /health` shows the current chunk count.

**Latency breakdown** through the API on Day 2 (Gemini, 30 rerank candidates), models warm, for the Apple/Dell question above. With Groq and 15 rerank candidates, the average over the evaluation set is **2.4 s** end to end.

| Stage | Time |
|---|---|
| Embed query | 26 ms |
| Hybrid search (vector + keyword) | 18 ms |
| Cross-encoder rerank (~30 passages, CPU) | 1,969 ms |
| LLM answer (`gemini-3.5-flash-lite`) | 4,276 ms |
| **Total** | **6.3 s** |

About 3,000 input / 430 output tokens per answer.

## Engineering notes

Real filings and real environments broke the naive approach in several places:

- **Running page headers.** Microsoft repeats "PART I / Item 1A" at the top of every page, which split its Risk Factors into one-page fragments (882 words instead of ~11,700). The parser merges consecutive headers of the same section and strips them from the text.
- **Non-standard 10-K layouts.** Integrated annual reports (e.g. GE, JPMorgan) have no "Item N" headings, and some filers put "Item 7: see page 45" pointers in place of the section. The parser falls back to section titles for key sections, flags short, missing or oversized sections, and reports coverage per filing. Filings that couldn't be parsed reliably (e.g. sections incorporated by reference from exhibits) were swapped for other companies.
- **Company names drowning the topic.** In a comparison question, searching Dell's filing for "Apple and Dell supply-chain risks" ranked chunks by how often they mention "Dell". Each company is now searched with the topic only ("supply-chain risks"), and results are interleaved so every company gets evidence. A regression test covers this.
- **Locked-down Windows machine.** Device Guard blocked psycopg's compiled driver and `pip.exe`. The project uses `pg8000`, a pure-Python Postgres driver, and runs tools via `python -m`.
- **Model availability.** Some Gemini models returned 503 (overloaded) or 404 (retired) on the free tier. `python -m app.llm --probe` tests each model, and the client falls back to backup models on 429/503 while failing fast on real errors such as a bad model name.
- **Staying on free tiers.** Mid-project, Gemini's free tier was withdrawn for the project (403 on every model). The OpenAI-compatible client made switching to Groq a configuration change. Work is spread across three Groq models (answers, question writing, judging) because each has its own daily token quota, and every evaluation script saves progress per question so a quota stop loses nothing.
- **A judge you can trust.** The judge is a different model family from the answer model, so it isn't grading its own work. Early runs silently mixed two judges (a fallback kicked in when the main judge hit a 1,000-output-token-per-minute cap); the judge now has a capped output and no fallback, each result records which model judged it, and `--rejudge` re-scores saved answers with one judge without regenerating them. The thinking model used as judge returned empty replies on long comparison prompts (its private reasoning used up the output cap), fixed by turning its reasoning off for judging.
- **Measuring the right thing.** The first run reported only 50% of answers cited. The answers were cited; gpt-oss writes `【3†L13-L17】` instead of `[3]`. Citations are now normalized to `[n]`, which also cleans up the answers users see. Citation rate: 100%.

## Setup

Requires Python 3.11+, Docker, and a Gemini (or Groq) API key.

```bash
python -m venv .venv
.venv\Scripts\activate                  # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
copy .env.example .env                  # macOS/Linux: cp .env.example .env
docker compose up -d                    # Postgres + pgvector on localhost:5432
```

In `.env`, set `SEC_USER_AGENT` (your name and email; SEC requires it) and `GEMINI_API_KEY`.

## Build the corpus (Day 1)

```bash
python -m ingest.edgar --tickers-file tickers.txt --per-company 1   # download (~5 min)
python -m ingest.parse                                               # split into sections, report quality
python -m ingest.chunk
python -m ingest.embed_load --reset                                  # embed + load (~15–40 min on CPU)
```

`ingest.parse` only processes companies listed in `tickers.txt`, so removing a ticker from the list removes it from the corpus.

## Ask questions (Day 2)

```bash
python -m app.llm --probe                # which models respond for your key
python -m app.ask "What supply-chain risks do Apple and Dell report?" --show-sources
python -m uvicorn app.api:app --reload   # then open http://127.0.0.1:8000/docs
```

Pick the provider and models in `.env` (Groq shown; Gemini works the same way with `LLM_PROVIDER=gemini`):

```
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_FALLBACK_MODELS=openai/gpt-oss-20b
TOP_K=4
CANDIDATES_PER_SEARCH=15
```

## Evaluate (Day 3)

```bash
python -m evals.generate              # ~100 questions: 70 single-company, 20 comparison, 10 unanswerable
python -m evals.generate --show       # review them; delete weak ones from evals/questions.jsonl
python -m evals.retrieval_eval        # no LLM calls: compares vector / keyword / hybrid / hybrid + rerank
python -m evals.answer_eval           # full pipeline + LLM judge (2 calls per question; resumable)
python -m evals.answer_eval --types compare --limit 10   # a subset by question type
python -m evals.answer_eval --rejudge # re-score saved answers with the current judge
```

Evaluation models, in `.env`: `EVAL_GEN_MODEL=openai/gpt-oss-20b`, `EVAL_JUDGE_MODEL=qwen/qwen3.8-27b`, `EVAL_CALL_INTERVAL_S=30` (stays under Groq's free-tier per-minute limits).

- **Question set** (`evals/questions.jsonl`): each question is written by an LLM from a sampled passage, so the passage it came from is the known right answer ("gold"). Comparison questions use two similar passages from different companies. Unanswerable questions are hand-written (companies not in the corpus, or information a 10-K doesn't contain).
- **Retrieval metrics**: Hit@k (gold passage in top k), MRR, section hit (right company and section), and the reranker's ceiling (gold passage among its candidates at all).
- **Answer metrics** (LLM judge): faithfulness (share of claims supported by the cited sources), correctness against the reference answer, citation rate, false refusals, and correct refusals on unanswerable questions.
- Results are written to `evals/results/*.md`. Answer runs are cached per question in `evals/cache/`, so a run stopped by a daily quota continues where it left off.

### API

| Endpoint | Purpose |
|---|---|
| `POST /ask` | `{"question": "..."}`, plus optional `tickers`, `fiscal_year`, `k`. Returns the answer, detected companies, the search query used, sources (with `cited` flags), token usage and per-stage timings. |
| `GET /health` | Chunk and company counts, active LLM provider and model |
| `GET /companies` | Tickers and fiscal years in the corpus |

## Code map

| Area | File | What it does |
|---|---|---|
| Download | `ingest/edgar.py` | Official EDGAR JSON APIs; stays under SEC's rate limit, retries on 429/5xx, skips files already downloaded |
| Parse | `ingest/parse.py` | Strips inline XBRL, flattens tables, splits by Item with running-header merging and title fallback; prints a quality report |
| Chunk | `ingest/chunk.py` | ~350-word paragraph-aware chunks, 50-word overlap aligned to sentence starts, metadata for citations |
| Load | `ingest/embed_load.py` | `bge-small-en-v1.5` embeddings in pgvector (HNSW) plus a generated `tsvector` column (GIN) for keyword search |
| Companies | `app/companies.py` | Detects companies in a question ("Apple", "J&J", "NVDA") and extracts the topic |
| Retrieval | `app/retrieval.py` | Per-company hybrid search, Reciprocal Rank Fusion, cross-encoder reranking, interleaving |
| Answering | `app/rag.py` | Numbered-source prompt; the model must cite `[n]` and say when the filings don't cover the question |
| LLM client | `app/llm.py` | Gemini or Groq through one OpenAI-compatible client; model probe and fallback |
| API | `app/api.py` | FastAPI service with input validation and warm-loaded models |
| Eval set | `evals/generate.py` | Samples passages across companies and sections, batches them into few LLM calls, resumable |
| Retrieval eval | `evals/retrieval_eval.py` | Hit@k, MRR, section hit, reranker ceiling per retrieval mode |
| Answer eval | `evals/answer_eval.py` | Runs the full pipeline and an LLM judge; faithfulness, correctness, refusals |

## Tests

```bash
pytest -q
```

Unit tests need no database or API key. Database integration tests run only against a separate database, so they can never touch your real data:

```bash
docker compose exec db createdb -U copilot filings_test   # once
set TEST_DATABASE_URL=postgresql://copilot:copilot@localhost:5432/filings_test
pytest -q
```
