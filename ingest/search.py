"""Quick sanity check: vector search over the loaded chunks.

Usage:
    python -m ingest.search "supply chain risks from reliance on Asian manufacturers"
    python -m ingest.search "AI investment plans" --ticker MSFT --k 3
"""
import argparse

from ingest.config import EMBED_MODEL
from ingest.db import connect, to_vector

# bge v1.5 recommends this prefix for short retrieval queries
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def vector_search(query: str, k: int = 5, ticker: str | None = None, model=None) -> list[tuple]:
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBED_MODEL)
    qvec = to_vector(model.encode(QUERY_PREFIX + query, normalize_embeddings=True))

    where, params = "", [qvec]
    if ticker:
        where, params = "WHERE ticker = %s", params + [ticker.upper()]
    sql = f"""
        SELECT ticker, fiscal_year, item, section_title,
               1 - (embedding <=> %s::vector) AS score, content
        FROM chunks
        {where}
        ORDER BY embedding <=> %s::vector   -- distance order uses the HNSW index
        LIMIT %s
    """
    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute(sql, params + [qvec, k])
        return cur.fetchall()
    finally:
        conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--ticker")
    a = ap.parse_args()
    for t, fy, item, title, score, content in vector_search(a.query, a.k, a.ticker):
        print(f"\n[{score:.3f}] {t} FY{fy} Item {item} ({title})")
        print("   " + content[:400].replace("\n", " ") + "...")
