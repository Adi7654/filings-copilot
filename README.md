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
| 3 | Evaluation set (~100 questions), retrieval recall@k, answer faithfulness | Planned |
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
                                  keyword search ─┴─► RRF fusion ─► cross-encoder rerank ─► top 6
                                                                                              │
                         cited answer ◄── Gemini (Flash-Lite, with fallback models) ◄──────────┘
```

## Results so far

**Corpus:** 50 companies' latest 10-K filings across tech, finance, healthcare, consumer, industrials, energy and telecom. 45 parse fully; 5 are partial (one section missing). `GET /health` shows the current chunk count.

**Latency** through the API, models warm, for the Apple/Dell question above:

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
python -m app.llm --probe                # which Gemini models respond for your key
python -m app.ask "What supply-chain risks do Apple and Dell report?" --show-sources
python -m uvicorn app.api:app --reload   # then open http://127.0.0.1:8000/docs
```

Pick the main and backup models in `.env`:

```
LLM_MODEL=gemini-3.5-flash-lite
LLM_FALLBACK_MODELS=gemini-3.1-flash-lite,gemini-3.1-flash-lite-preview
```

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
