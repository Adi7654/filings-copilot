"""Split parsed sections into overlapping, paragraph-aware chunks.

Each chunk keeps its metadata (company, year, item) so answers can cite their source,
and gets a short header prepended for embedding, which helps retrieval tell
"Apple risk factors" apart from "Dell risk factors".

Usage:
    python -m ingest.chunk
"""
import json
import re

from ingest.config import CHUNK_OVERLAP_WORDS, CHUNK_WORDS, CHUNKS_PATH, PARSED_DIR
from ingest.parse import ITEM_TITLES


def split_paragraphs(text: str, max_words: int) -> list[str]:
    """Paragraphs, with any paragraph longer than max_words broken on sentence ends."""
    paras = []
    for p in (p.strip() for p in text.split("\n\n")):
        if not p:
            continue
        words = p.split()
        if len(words) <= max_words:
            paras.append(p)
            continue
        sentences, buf = p.replace("\n", " ").split(". "), []
        for s in sentences:
            if buf and len(" ".join(buf).split()) + len(s.split()) > max_words:
                paras.append(". ".join(buf) + ".")
                buf = []
            buf.append(s)
        if buf:
            paras.append(". ".join(buf))
    return paras


def overlap_tail(text: str, overlap: int) -> str:
    """Last ~overlap words, trimmed to start at a sentence boundary so chunks don't open mid-sentence."""
    if not overlap:
        return ""
    tail = " ".join(text.split()[-overlap:])
    m = re.search(r"[.!?][\"\u201d)]?\s+(?=[A-Z])", tail)
    return tail[m.end():] if m else tail


def chunk_section(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    paras = split_paragraphs(text, size)
    chunks, cur = [], []
    for p in paras:
        if cur and len(" ".join(cur).split()) + len(p.split()) > size:
            chunks.append("\n\n".join(cur))
            cur = [t] if (t := overlap_tail(" ".join(cur), overlap)) else []
        cur.append(p)
    if cur:
        chunks.append("\n\n".join(cur))
    # Words that are only overlap carry no new content
    return [c for c in chunks if len(c.split()) > overlap]


def build_chunks() -> int:
    n = 0
    with CHUNKS_PATH.open("w") as out:
        for path in sorted(PARSED_DIR.glob("*.json")):
            doc = json.loads(path.read_text())
            for item, text in doc["sections"].items():
                title = ITEM_TITLES.get(item, f"Item {item}")
                for idx, body in enumerate(chunk_section(text)):
                    header = f"{doc['ticker']} 10-K FY{doc['fiscal_year']} | Item {item}: {title}"
                    rec = {
                        "chunk_id": f"{doc['ticker']}_{doc['fiscal_year']}_{item}_{idx:04d}",
                        "ticker": doc["ticker"],
                        "fiscal_year": int(doc["fiscal_year"]),
                        "item": item,
                        "section_title": title,
                        "chunk_index": idx,
                        "source_url": doc["url"],
                        "content": body,
                        "embed_text": f"{header}\n\n{body}",
                    }
                    out.write(json.dumps(rec) + "\n")
                    n += 1
    print(f"Wrote {n} chunks to {CHUNKS_PATH}")
    return n


if __name__ == "__main__":
    build_chunks()
