"""Turn raw 10-K HTML into clean text split by Item (1, 1A, 7, 7A, 8, ...).

Usage:
    python -m ingest.parse
"""
import json
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from ingest.config import PARSED_DIR, RAW_DIR, ROOT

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


# Plain section titles, for filings whose real sections are not labelled "Item N"
# (integrated annual reports like GE/JPM/MS, or "Item 7: see page 45" pointers like Chevron).
SECTION_TITLES = {
    "1": r"business",
    "1A": r"risk\s+factors",
    "1C": r"cybersecurity",
    "2": r"properties",
    "3": r"legal\s+proceedings",
    "7": r"management[\u2019'`]?s?\s+discussion\s+and\s+analysis"
         r"(?:\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations)?",
    "7A": r"quantitative\s+and\s+qualitative\s+disclosures?\s+about\s+market\s+risks?",
    "8": r"(?:consolidated\s+)?financial\s+statements(?:\s+and\s+supplementary\s+data)?",
}
# A heading line is the title alone, optionally preceded by "Part II" / "Item 7".
TITLE_RES = {
    item: re.compile(
        rf"^[ \t]*(?:part\s+[iv]+[ \t]*[.:\-\u2013\u2014]?[ \t]*)?"
        rf"(?:item\s+\d{{1,2}}[a-c]?[ \t]*[.:\-\u2013\u2014]?[ \t]*)?{title}[ \t]*[.:]?[ \t]*$",
        re.I | re.M,
    )
    for item, title in SECTION_TITLES.items()
}
# Below this many words, a key section is probably a cross-reference, so try the title fallback.
SHORT_SECTION_WORDS = {"1": 1000, "1A": 1000, "7": 1000, "8": 1000}


def longest_spans(text: str, markers: list[tuple[int, str]]) -> dict[str, str]:
    """markers: (position, item) sorted by position. Returns the longest span per item.

    Consecutive markers of the same item are merged into one span (running page headers).
    """
    best: dict[str, str] = {}
    i = 0
    while i < len(markers):
        pos, item = markers[i]
        j = i + 1
        while j < len(markers) and markers[j][1] == item:
            j += 1
        end = markers[j][0] if j < len(markers) else len(text)
        body = text[pos:end].strip()
        if len(body.split()) >= MIN_SECTION_WORDS and len(body) > len(best.get(item, "")):
            best[item] = body
        i = j
    return best


def split_items(text: str) -> dict[str, str]:
    """Split filing text into {item_id: section_text}.

    A 10-K mentions each Item several times (table of contents, cross-references, the real
    heading), and some filers repeat "PART I / Item 1A" as a running header on every page.
      1. Split on "Item N" headings; for each item keep the longest span.
      2. If a key item is missing or suspiciously short, split again using plain section
         titles ("Risk Factors", "Management's Discussion and Analysis", ...) as headings too,
         and keep that version if it is longer.
      3. Remove repeated page-header lines from each body.
    """
    item_markers = [(m.start(), m.group(1).upper()) for m in ITEM_RE.finditer(text)]
    sections = longest_spans(text, item_markers)

    # Only the key sections get the title fallback: minor titles such as "Legal Proceedings" or
    # "Cybersecurity" also appear as subheadings inside the notes and would swallow the filing.
    needs_fallback = [k for k, n in SHORT_SECTION_WORDS.items() if len(sections.get(k, "").split()) < n]
    if needs_fallback:
        title_markers = [(m.start(), k) for k, rx in TITLE_RES.items() for m in rx.finditer(text)]
        fallback = longest_spans(text, sorted(set(item_markers + title_markers)))
        for k in needs_fallback:
            if len(fallback.get(k, "")) > len(sections.get(k, "")):
                sections[k] = fallback[k]

    return {k: strip_running_headers(v, k) for k, v in sections.items() if k in ITEM_TITLES}


def strip_running_headers(body: str, item: str) -> str:
    """Drop repeated page-header lines ("PART I", "Item 1A") after the section's first line."""
    first, _, rest = body.partition("\n")
    header = re.compile(
        rf"^\s*(part\s+[iv]+\s*)?(item\s+{re.escape(item)}\s*[\.:\-–—]?\s*)?$", re.I | re.M
    )
    rest = header.sub("", rest)
    rest = re.sub(r"\n{3,}", "\n\n", rest)
    return f"{first}\n{rest}".strip()


def read_tickers(path=ROOT / "tickers.txt") -> set[str]:
    return {line.split("#")[0].strip().upper() for line in open(path) if line.split("#")[0].strip()}


def parse_all() -> None:
    """Parse every downloaded filing whose company is in tickers.txt.

    Filings of companies removed from tickers.txt are skipped, and their old parsed
    files are deleted so they don't reach the chunking step.
    """
    tickers = read_tickers()
    for old in PARSED_DIR.glob("*.json"):
        if old.stem.split("_")[0] not in tickers:
            old.unlink()
    all_files = sorted(RAW_DIR.glob("*.html"))
    files = [f for f in all_files if f.stem.split("_")[0] in tickers]
    if not files:
        print("No raw filings found. Run: python -m ingest.edgar ...")
        return
    skipped = len(all_files) - len(files)
    if skipped:
        print(f"Skipping {skipped} downloaded filings not in tickers.txt\n")
    flagged = []
    for html_path in files:
        meta = json.loads(html_path.with_suffix(".json").read_text())
        text = html_to_text(html_path.read_text(encoding="utf-8", errors="ignore"))
        sections = split_items(text)
        out = {**meta, "sections": sections}
        (PARSED_DIR / f"{html_path.stem}.json").write_text(json.dumps(out))

        total_words = len(text.split())
        kept_words = sum(len(v.split()) for v in sections.values())
        coverage = kept_words / total_words if total_words else 0
        found = ", ".join(f"{k}({len(sections[k].split())}w)" for k in ITEM_TITLES if k in sections)
        problems = [f"missing {k}" for k in ("1", "1A", "7") if k not in sections]
        if coverage < 0.5:
            problems.append("low coverage: sections may be split wrongly")
        problems += [f"short {k}" for k in ("7", "8") if k in sections and len(sections[k].split()) < 1000]
        problems += [f"{k} oversized ({len(v.split()) / total_words:.0%} of filing)"
                     for k, v in sections.items() if total_words and len(v.split()) > 0.6 * total_words]
        flag = f"  <-- {'; '.join(problems)}" if problems else ""
        if problems:
            flagged.append(html_path.stem)
        print(f"{html_path.stem}: {total_words}w total, {coverage:.0%} kept | {found}{flag}")

    print(f"\n{len(files) - len(flagged)}/{len(files)} filings clean.")
    if flagged:
        print("Flagged: " + ", ".join(flagged))


if __name__ == "__main__":
    parse_all()
