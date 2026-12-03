"""FastAPI service.

Run (from the project folder, venv active):
    python -m uvicorn app.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import rag
from app.retrieval import embedder, reranker
from app.settings import LLM_MODEL, LLM_PROVIDER, TOP_K
from ingest.db import connect

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the embedding and reranking models once, so the first question isn't slow.
    embedder()
    reranker()
    yield


app = FastAPI(title="Financial Filings Copilot", version="0.2.0", lifespan=lifespan)
# The Day 6 Next.js frontend will call this API from another port.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AskRequest(BaseModel):
    # The docs page pre-fills this example, so it must be a working request.
    model_config = {"json_schema_extra": {"examples": [
        {"question": "What supply-chain risks do Apple and Dell report?"}
    ]}}

    question: str = Field(..., min_length=3, max_length=1000)
    tickers: list[str] | None = Field(None, description="Limit to these companies, e.g. [\"AAPL\"]. "
                                                         "Omit to detect them from the question.")
    fiscal_year: int | None = Field(None, description="Omit to search all years.")
    k: int = Field(TOP_K, ge=1, le=15, description="Number of sources given to the LLM")


@app.get("/health")
def health() -> dict:
    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT count(*), count(DISTINCT ticker) FROM chunks")
        chunks, companies = cur.fetchone()
    finally:
        conn.close()
    return {"status": "ok", "chunks": chunks, "companies": companies,
            "llm": {"provider": LLM_PROVIDER, "model": LLM_MODEL}}


@app.get("/companies")
def companies() -> list[dict]:
    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT ticker, fiscal_year, count(*) FROM chunks GROUP BY 1, 2 ORDER BY 1")
        return [{"ticker": t, "fiscal_year": fy, "chunks": n} for t, fy, n in cur.fetchall()]
    finally:
        conn.close()


def _known_tickers() -> set[str]:
    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT DISTINCT ticker FROM chunks")
        return {r[0] for r in cur.fetchall()}
    finally:
        conn.close()


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if req.tickers:
        req.tickers = [t.strip().upper() for t in req.tickers if t.strip()]
        unknown = sorted(set(req.tickers) - _known_tickers())
        if unknown:
            raise HTTPException(status_code=422, detail=f"Unknown tickers: {unknown}. "
                                                        "See GET /companies, or omit 'tickers' to auto-detect.")
    req.tickers = req.tickers or None   # [] means "auto-detect", same as omitted
    req.fiscal_year = req.fiscal_year or None  # 0 means "all years"
    try:
        return rag.answer(req.question, k=req.k, tickers=req.tickers, fiscal_year=req.fiscal_year)
    except Exception as e:  # surface provider errors (bad key, rate limit) clearly
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e
