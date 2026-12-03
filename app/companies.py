"""Detect which companies a question is about, so retrieval can search each one.

Without this, "Compare Apple and Dell's supply-chain risks" tends to return only Apple
chunks, because one company's wording happens to match better.
"""
import re

# ticker -> names people use. Short tickers that are also common words (T, F, MA, MS, HD, BA)
# are only matched through their company names.
ALIASES: dict[str, list[str]] = {
    "AAPL": ["Apple"],
    "ABBV": ["AbbVie"],
    "ABT": ["Abbott"],
    "ACN": ["Accenture"],
    "ADBE": ["Adobe"],
    "AMD": ["AMD", "Advanced Micro Devices"],
    "AMZN": ["Amazon"],
    "AVGO": ["Broadcom"],
    "AXP": ["American Express", "Amex"],
    "BA": ["Boeing"],
    "CAT": ["Caterpillar"],
    "COST": ["Costco"],
    "CRM": ["Salesforce"],
    "CSCO": ["Cisco"],
    "CVX": ["Chevron"],
    "DELL": ["Dell"],
    "DIS": ["Disney", "Walt Disney"],
    "F": ["Ford"],
    "GM": ["General Motors", "GM"],
    "GOOGL": ["Google", "Alphabet"],
    "GS": ["Goldman Sachs", "Goldman"],
    "HD": ["Home Depot"],
    "HON": ["Honeywell"],
    "HPQ": ["HP Inc", "Hewlett-Packard"],
    "JNJ": ["Johnson & Johnson", "Johnson and Johnson", "J&J"],
    "KO": ["Coca-Cola", "Coca Cola", "Coke"],
    "LLY": ["Eli Lilly", "Lilly"],
    "LMT": ["Lockheed Martin", "Lockheed"],
    "MA": ["Mastercard"],
    "MCD": ["McDonald's", "McDonalds", "McDonald’s"],
    "META": ["Meta Platforms", "Meta", "Facebook"],
    "MRK": ["Merck"],
    "MS": ["Morgan Stanley"],
    "MSFT": ["Microsoft"],
    "NFLX": ["Netflix"],
    "NKE": ["Nike"],
    "NVDA": ["Nvidia", "NVIDIA"],
    "ORCL": ["Oracle"],
    "PEP": ["PepsiCo", "Pepsi"],
    "PG": ["Procter & Gamble", "Procter and Gamble", "P&G"],
    "QCOM": ["Qualcomm"],
    "SBUX": ["Starbucks"],
    "T": ["AT&T"],
    "TGT": ["Target Corporation", "Target"],
    "TMO": ["Thermo Fisher"],
    "TSLA": ["Tesla"],
    "TXN": ["Texas Instruments"],
    "UNH": ["UnitedHealth", "United Health"],
    "UPS": ["UPS", "United Parcel Service"],
    "VZ": ["Verizon"],
    "XOM": ["ExxonMobil", "Exxon Mobil", "Exxon"],
}
# Tickers typed in capitals are matched too, if they are 3+ letters (so "T" or "MA" are not).
_TICKER_RE = re.compile(r"\b([A-Z]{3,5})\b")


def _name_pattern(name: str) -> re.Pattern:
    # Case-insensitive, except names that are also ordinary words (Target, Meta, Apple...)
    # where we require the capital letter.
    # All-caps names (GM, UPS, AMD) must also be typed in capitals.
    case_sensitive = name.isupper() or name.lower() in _COMMON_WORDS
    flags = 0 if case_sensitive else re.I
    return re.compile(rf"(?<![\w&]){re.escape(name)}(?:'s|’s)?(?![\w&])", flags)


_COMMON_WORDS = {"target", "meta", "apple", "oracle", "lilly", "coke", "amex", "dell", "ford"}
_PATTERNS = [(t, _name_pattern(n)) for t, names in ALIASES.items() for n in names]


def detect_tickers(question: str, known: set[str] | None = None) -> list[str]:
    """Tickers mentioned in the question, in order of first mention."""
    hits: dict[str, int] = {}
    for ticker, pattern in _PATTERNS:
        m = pattern.search(question)
        if m:
            hits[ticker] = min(hits.get(ticker, m.start()), m.start())
    for m in _TICKER_RE.finditer(question):
        if m.group(1) in ALIASES:
            hits.setdefault(m.group(1), m.start())
    found = sorted(hits, key=hits.get)
    return [t for t in found if known is None or t in known]


def strip_companies(question: str, tickers: list[str]) -> str:
    """Remove the named companies from a question, leaving the topic.

    "Compare Apple and Dell's supply-chain risks" -> "Compare supply-chain risks".
    Used when each company is searched separately: inside Dell's filing the word "Dell" is
    everywhere, so leaving it in the query ranks chunks by brand mentions, not by topic.
    """
    mark = "\x00"
    out = question
    for ticker, pattern in _PATTERNS:
        if ticker in tickers:
            out = pattern.sub(mark, out)
    for t in tickers:
        out = re.sub(rf"\b{re.escape(t)}(?:'s|\u2019s)?\b", mark, out)
    # "X and Y", "X, Y and Z", "X vs Y" -> one marker
    joiner = r"\s*(?:,|&|\band\b|\bor\b|\bvs\.?|\bversus\b)\s*"
    out = re.sub(rf"{mark}(?:{joiner}{mark})+", mark, out, flags=re.I)
    # "between X" / "for X" / "do X report" -> drop the marker and a preposition right before it
    out = re.sub(rf"\b(?:between|for|at|of|from|by)\s+{mark}", " ", out, flags=re.I)
    out = out.replace(mark, " ")
    return re.sub(r"\s{2,}", " ", out).replace(" ?", "?").strip(" ,")
