"""Quick sanity check: vector search over the loaded chunks.

Usage:
    python -m ingest.search "supply chain risks from reliance on Asian manufacturers"
    python -m ingest.search "AI investment plans" --ticker MSFT --k 3
"""
import argparse

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from ingest.config import DATABASE_URL, EMBED_MODEL

# bge v1.5 recommends this prefix for short retrieval queries
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def search(query: str, k: int, ticker: str | None) -> None:
    model = SentenceTransformer(EMBED_MODEL)
    qvec = model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
    sql = """
        SELECT ticker, fiscal_year, item, section_title, 1 - (embedding <=> %s) AS score, content
        FROM chunks
        {where}
        ORDER BY embedding <=> %s
        LIMIT %s
    """
    params: list = [qvec]
    where = ""
    if ticker:
        where = "WHERE ticker = %s"
        params.append(ticker.upper())
    params += [qvec, k]

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        for t, fy, item, title, score, content in conn.execute(sql.format(where=where), params):
            print(f"\n[{score:.3f}] {t} FY{fy} Item {item} ({title})")
            print("   " + content[:400].replace("\n", " ") + "...")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--ticker")
    a = ap.parse_args()
    search(a.query, a.k, a.ticker)
