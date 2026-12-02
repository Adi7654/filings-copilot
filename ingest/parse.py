"""Turn raw 10-K HTML into clean text split by Item (1, 1A, 7, 7A, 8, ...).

Usage:
    python -m ingest.parse
"""
import json
import re

from bs4 import BeautifulSoup

from ingest.config import PARSED_DIR, RAW_DIR

# Items we keep; these carry most of what an analyst asks about.
ITEM_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "5": "Market for Registrant's Common Equity",
    "7": "Management's Discussion and Analysis (MD&A)",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
}

# "Item 1A." / "ITEM 7 -" / "Item 7A:" at the start of a line.
ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[a-c]?)\s*[\.:\-–—]?", re.IGNORECASE | re.MULTILINE)

MIN_SECTION_WORDS = 50  # shorter "sections" are table-of-contents lines or cross-references


def html_to_text(html: str) -> str:
    """Strip HTML to text, keeping block structure and turning tables into pipe-separated rows."""
    soup = BeautifulSoup(html, "lxml")

    # Inline XBRL filings hide machine-readable data in <ix:header>; drop it and scripts/styles.
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for div in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        div.decompose()

    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in {"$", "%", ")"}]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(rows) + "\n" if rows else "")

    text = soup.get_text("\n")
    text = text.replace("\xa0", " ").replace("​", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Lone page numbers / "Table of Contents" links between pages
    text = re.sub(r"^\s*(\d{1,3}|table of contents)\s*$", "", text, flags=re.I | re.M)
    return text.strip()


def split_items(text: str) -> dict[str, str]:
    """Split filing text into {item_id: section_text}.

    A 10-K mentions each Item several times (table of contents, cross-references, the real
    heading). For each item we keep the candidate span with the most words, which is almost
    always the actual section body.
    """
    matches = list(ITEM_RE.finditer(text))
    best: dict[str, str] = {}
    for i, m in enumerate(matches):
        item = m.group(1).upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start():end].strip()
        if len(body.split()) < MIN_SECTION_WORDS:
            continue
        if len(body) > len(best.get(item, "")):
            best[item] = body
    return {k: v for k, v in best.items() if k in ITEM_TITLES}


def parse_all() -> None:
    files = sorted(RAW_DIR.glob("*.html"))
    if not files:
        print("No raw filings found. Run: python -m ingest.edgar ...")
        return
    for html_path in files:
        meta = json.loads(html_path.with_suffix(".json").read_text())
        sections = split_items(html_to_text(html_path.read_text(encoding="utf-8", errors="ignore")))
        out = {**meta, "sections": sections}
        (PARSED_DIR / f"{html_path.stem}.json").write_text(json.dumps(out))
        found = ", ".join(f"{k}({len(v.split())}w)" for k, v in sections.items())
        missing = [k for k in ("1", "1A", "7") if k not in sections]
        flag = f"  <-- missing {missing}" if missing else ""
        print(f"{html_path.stem}: {found}{flag}")


if __name__ == "__main__":
    parse_all()
