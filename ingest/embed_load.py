"""Embed chunks and load them into Postgres + pgvector.

The table also gets a full-text (tsvector) column, so Day 2's hybrid search
(keyword + vector) runs inside Postgres with no extra service.

Usage:
    python -m ingest.embed_load            # embed + upsert all chunks
    python -m ingest.embed_load --reset    # drop and recreate the table first
"""
import argparse
import json

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from ingest.config import CHUNKS_PATH, DATABASE_URL, EMBED_MODEL

BATCH = 64

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,
    ticker        TEXT NOT NULL,
    fiscal_year   INT  NOT NULL,
    item          TEXT NOT NULL,
    section_title TEXT NOT NULL,
    chunk_index   INT  NOT NULL,
    source_url    TEXT NOT NULL,
    content       TEXT NOT NULL,
    embedding     vector({dim}) NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_filter ON chunks (ticker, fiscal_year, item);
"""

UPSERT = """
INSERT INTO chunks (chunk_id, ticker, fiscal_year, item, section_title, chunk_index, source_url, content, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (chunk_id) DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding
"""


def load(reset: bool) -> None:
    records = [json.loads(line) for line in CHUNKS_PATH.open()]
    if not records:
        print("No chunks. Run: python -m ingest.chunk")
        return

    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()
    print(f"Embedding {len(records)} chunks with {EMBED_MODEL} (dim={dim})")

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        if reset:
            conn.execute("DROP TABLE IF EXISTS chunks")
        for stmt in SCHEMA.format(dim=dim).split(";"):
            if stmt.strip():
                conn.execute(stmt)

        for start in range(0, len(records), BATCH):
            batch = records[start:start + BATCH]
            # bge models: documents are embedded as-is; queries get an instruction prefix (see search.py)
            vecs = model.encode([r["embed_text"] for r in batch], normalize_embeddings=True)
            with conn.cursor() as cur:
                cur.executemany(UPSERT, [
                    (r["chunk_id"], r["ticker"], r["fiscal_year"], r["item"], r["section_title"],
                     r["chunk_index"], r["source_url"], r["content"], v)
                    for r, v in zip(batch, vecs)
                ])
            print(f"  {min(start + BATCH, len(records))}/{len(records)}")

        total = conn.execute("SELECT count(*), count(DISTINCT ticker) FROM chunks").fetchone()
        print(f"Done: {total[0]} chunks from {total[1]} companies in the database")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    load(ap.parse_args().reset)
