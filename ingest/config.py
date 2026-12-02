"""Central settings, read from environment variables (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # downloaded 10-K HTML + metadata
PARSED_DIR = DATA_DIR / "parsed"    # one JSON per filing: {item -> text}
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

# SEC requires a descriptive User-Agent with contact info, or it blocks you.
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://copilot:copilot@localhost:5432/filings")

# bge-small: 384 dims, fast on CPU. Swap to BAAI/bge-base-en-v1.5 (768) for better quality.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Chunking (in words; ~1 word ≈ 1.3 tokens)
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "350"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "50"))

for d in (RAW_DIR, PARSED_DIR):
    d.mkdir(parents=True, exist_ok=True)
