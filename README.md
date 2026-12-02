# Financial Filings Copilot

RAG copilot over SEC 10-K filings, with a fine-tuned small language model for routing and extraction.

**Day 1 (this code):** download 10-Ks → parse into Items → chunk → embed → load into Postgres + pgvector.

```
EDGAR ──► data/raw/*.html ──► data/parsed/*.json ──► data/chunks.jsonl ──► Postgres (pgvector + full-text)
 edgar.py        parse.py              chunk.py              embed_load.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your real name + email in SEC_USER_AGENT
docker compose up -d        # starts Postgres with pgvector on localhost:5432
```

## Run Day 1

```bash
# 1. Try 2 companies first to check everything works
python -m ingest.edgar --tickers AAPL MSFT --per-company 1
python -m ingest.parse
python -m ingest.chunk
python -m ingest.embed_load --reset
python -m ingest.search "supply chain risks from manufacturing in Asia"

# 2. Then the full set (50 companies, ~5 minutes to download)
python -m ingest.edgar --tickers-file tickers.txt --per-company 1
python -m ingest.parse
python -m ingest.chunk
python -m ingest.embed_load
```

Embedding about 25K chunks with `bge-small` takes roughly 15–30 minutes on a laptop CPU. To speed it up, run `embed_load.py` on Colab with a GPU, or lower the company count while you build.

## Tests

```bash
pytest -q
```

## What each step does

| Step | File | Notes |
|---|---|---|
| Download | `ingest/edgar.py` | Uses the official EDGAR JSON APIs. Stays under SEC's 10 requests/sec limit and retries on 429/5xx. Skips files you already have. |
| Parse | `ingest/parse.py` | Removes inline-XBRL data, turns tables into `a \| b \| c` rows, splits text by Item. For each Item it keeps the longest matching span, which skips the table of contents. Prints a warning if Items 1, 1A or 7 are missing. |
| Chunk | `ingest/chunk.py` | About 350-word, paragraph-aware chunks with 50-word overlap. Each chunk keeps company, year, Item and source URL for citations, and gets a `AAPL 10-K FY2025 \| Item 1A: Risk Factors` header before embedding. |
| Load | `ingest/embed_load.py` | Stores embeddings (HNSW cosine index) plus a generated `tsvector` column (GIN index), ready for Day 2 hybrid search. |

## Day 1 checklist

- [ ] `python -m ingest.parse` shows Items 1, 1A and 7 for nearly every company (a few odd filings are normal; note them)
- [ ] Spot-check 2–3 chunks in `data/chunks.jsonl` for clean text
- [ ] `ingest.search` returns relevant Risk Factors chunks for a risk question
- [ ] Write down: number of filings, number of chunks, embedding time. These go in your README and resume.
