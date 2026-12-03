"""Turn raw 10-K HTML into clean text split by Item (1, 1A, 7, 7A, 8, ...).

Usage:
    python -m ingest.parse
"""
import json
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from ingest.config import PARSED_DIR, RAW_DIR

# Modern 10-Ks are inline-XBRL (XHTML); the HTML parser handles them fine.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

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
    # Page footers such as "Apple Inc. | 2026 Form 10-K | 6"
    text = re.sub(r"^[^\n]{0,80}\bForm\s+10-K\b[^\n]{0,20}\|\s*\d{1,3}\s*$", "", text, flags=re.I | re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_items(text: str) -> dict[str, str]:
    """Split filing text into {item_id: section_text}.

    A 10-K mentions each Item several times (table of contents, cross-references, the real
    heading). Some filers (e.g. Microsoft) also repeat "PART I / Item 1A" as a running header
    on every page. So:
      1. consecutive matches of the SAME item are merged into one span (running headers);
      2. for each item we keep the longest span, which is the actual section body;
      3. the repeated header lines are removed from that body.
    """
    matches = list(ITEM_RE.finditer(text))
    best: dict[str, str] = {}
    i = 0
    while i < len(matches):
        item = matches[i].group(1).upper()
        j = i + 1
        while j < len(matches) and matches[j].group(1).upper() == item:
            j += 1
        end = matches[j].start() if j < len(matches) else len(text)
        body = text[matches[i].start():end].strip()
        if len(body.split()) >= MIN_SECTION_WORDS and len(body) > len(best.get(item, "")):
            best[item] = body
        i = j
    return {k: strip_running_headers(v, k) for k, v in best.items() if k in ITEM_TITLES}


def strip_running_headers(body: str, item: str) -> str:
    """Drop repeated page-header lines ("PART I", "Item 1A") after the section's first line."""
    first, _, rest = body.partition("\n")
    header = re.compile(
        rf"^\s*(part\s+[iv]+\s*)?(item\s+{re.escape(item)}\s*[\.:\-–—]?\s*)?$", re.I | re.M
    )
    rest = header.sub("", rest)
    rest = re.sub(r"\n{3,}", "\n\n", rest)
    return f"{first}\n{rest}".strip()


def parse_all() -> None:
    files = sorted(RAW_DIR.glob("*.html"))
    if not files:
        print("No raw filings found. Run: python -m ingest.edgar ...")
        return
    for html_path in files:
        meta = json.loads(html_path.with_suffix(".json").read_text())
        text = html_to_text(html_path.read_text(encoding="utf-8", errors="ignore"))
        sections = split_items(text)
        out = {**meta, "sections": sections}
        (PARSED_DIR / f"{html_path.stem}.json").write_text(json.dumps(out))

        total_words = len(text.split())
        kept_words = sum(len(v.split()) for v in sections.values())
        coverage = kept_words / total_words if total_words else 0
        found = ", ".join(f"{k}({len(v.split())}w)" for k, v in sections.items())
        problems = [f"missing {k}" for k in ("1", "1A", "7") if k not in sections]
        if coverage < 0.5:
            problems.append("low coverage: sections may be split wrongly")
        flag = f"  <-- {'; '.join(problems)}" if problems else ""
        print(f"{html_path.stem}: {total_words}w total, {coverage:.0%} kept | {found}{flag}")


if __name__ == "__main__":
    parse_all()
