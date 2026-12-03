"""Offline tests for parsing and chunking (no network, no database)."""
from ingest.chunk import chunk_section
from ingest.parse import html_to_text, split_items

FILLER = " ".join(f"word{i}" for i in range(120))

SAMPLE_10K = f"""
<html><body>
<ix:header><p>hidden xbrl junk</p></ix:header>
<p>TABLE OF CONTENTS</p>
<table>
<tr><td>Item 1.</td><td>Business</td><td>3</td></tr>
<tr><td>Item 1A.</td><td>Risk Factors</td><td>10</td></tr>
<tr><td>Item 7.</td><td>MD&amp;A</td><td>30</td></tr>
</table>
<p>Item 1. Business</p>
<p>We design phones. {FILLER}</p>
<p>Item 1A. Risk Factors</p>
<p>Our supply chain depends on manufacturers in Asia. {FILLER}</p>
<p>See Item 7 for more.</p>
<p>Item 7. Management&#8217;s Discussion and Analysis</p>
<p>Revenue grew.&#160;{FILLER}</p>
<table>
<tr><th>Segment</th><th>2025</th><th>2024</th></tr>
<tr><td>iPhone</td><td>$</td><td>200,000</td><td>$</td><td>190,000</td></tr>
</table>
<p>Item 8. Financial Statements</p>
<p>{FILLER}</p>
</body></html>
"""


def test_html_to_text_strips_xbrl_and_flattens_tables():
    text = html_to_text(SAMPLE_10K)
    assert "hidden xbrl junk" not in text
    assert "iPhone | 200,000 | 190,000" in text
    assert "\xa0" not in text


def test_split_items_skips_table_of_contents():
    sections = split_items(html_to_text(SAMPLE_10K))
    assert set(sections) == {"1", "1A", "7", "8"}
    assert "supply chain" in sections["1A"]
    assert "Revenue grew" in sections["7"]
    # The real section body, not the one-line TOC entry
    assert len(sections["1"].split()) > 100


def test_chunk_section_sizes_and_overlap():
    paras = [" ".join(f"p{p}w{i}" for i in range(100)) for p in range(10)]  # 1,000 words
    chunks = chunk_section("\n\n".join(paras), size=350, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 350 + 50 for c in chunks)
    # Consecutive chunks share overlap words
    assert chunks[0].split()[-1] in chunks[1]


def test_long_paragraph_is_split_on_sentences():
    long_para = ". ".join(" ".join(["token"] * 40) for _ in range(30))  # 1,200 words, one paragraph
    chunks = chunk_section(long_para, size=350, overlap=0)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 360 for c in chunks)


def test_running_page_headers_are_merged():
    """Microsoft-style 10-K: 'PART I / Item 1A' repeated at the top of every page."""
    page = " ".join(f"risk{i}" for i in range(200))
    text = "\n".join([
        "Item 1. Business", FILLER,
        "PART I", "Item 1", FILLER,                      # running header on page 2 of Item 1
        "Item 1A. Risk Factors", page,
        "PART I", "Item 1A", page,                       # page 2 header
        "PART I", "Item 1A", page,                       # page 3 header
        "Item 7. Management's Discussion and Analysis", FILLER,
    ])
    sections = split_items(text)
    # All three pages of Risk Factors land in one section (not 200-word fragments)
    assert len(sections["1A"].split()) >= 600
    assert len(sections["1"].split()) >= 240
    # Repeated header lines are stripped, the real heading is kept
    assert sections["1A"].startswith("Item 1A. Risk Factors")
    assert "\nItem 1A\n" not in sections["1A"] and "PART I" not in sections["1A"]


def test_page_footer_removed():
    html = "<p>Tariffs could be restrictive.</p><p>Apple Inc. | 2026 Form 10-K | 6</p><p>Many of the operations.</p>"
    text = html_to_text(html)
    assert "Form 10-K" not in text
    assert "Tariffs could be restrictive." in text and "Many of the operations." in text


def test_overlap_starts_at_sentence_boundary():
    sent = "The company relies on suppliers in many regions of the world for components."  # 14 words
    paras = [" ".join([sent] * 8) for _ in range(5)]  # ~560 words per paragraph pair boundary
    chunks = chunk_section("\n\n".join(paras), size=350, overlap=50)
    for c in chunks[1:]:
        assert c.startswith("The company"), c[:40]
