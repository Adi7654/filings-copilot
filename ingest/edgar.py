"""Download 10-K filings from SEC EDGAR.

Usage:
    python -m ingest.edgar --tickers-file tickers.txt --per-company 1
    python -m ingest.edgar --tickers AAPL MSFT --per-company 2
"""
import argparse
import json
import sys
import time

import requests

from ingest.config import RAW_DIR, SEC_USER_AGENT

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

# SEC fair-access limit is 10 requests/second; stay well under it.
REQUEST_GAP_SECONDS = 0.15


class Edgar:
    def __init__(self, user_agent: str):
        if not user_agent or "@" not in user_agent:
            sys.exit("Set SEC_USER_AGENT in .env, e.g. 'Your Name your.email@example.com'")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self._last = 0.0

    def get(self, url: str) -> requests.Response:
        wait = REQUEST_GAP_SECONDS - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(4):
            resp = self.session.get(url, timeout=30)
            self._last = time.time()
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp
        resp.raise_for_status()
        return resp

    def ticker_to_cik(self) -> dict[str, int]:
        data = self.get(TICKER_MAP_URL).json()
        return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}

    def latest_10ks(self, cik: int, n: int) -> list[dict]:
        """Return metadata for the n most recent original 10-K filings (no amendments)."""
        recent = self.get(SUBMISSIONS_URL.format(cik=cik)).json()["filings"]["recent"]
        out = []
        for i, form in enumerate(recent["form"]):
            if form != "10-K":
                continue
            out.append({
                "accession": recent["accessionNumber"][i],
                "filing_date": recent["filingDate"][i],
                "report_date": recent["reportDate"][i],
                "primary_doc": recent["primaryDocument"][i],
            })
            if len(out) == n:
                break
        return out


def download(tickers: list[str], per_company: int) -> None:
    edgar = Edgar(SEC_USER_AGENT)
    cik_map = edgar.ticker_to_cik()

    for ticker in tickers:
        ticker = ticker.upper()
        cik = cik_map.get(ticker)
        if cik is None:
            print(f"[skip] {ticker}: ticker not found on EDGAR")
            continue
        try:
            filings = edgar.latest_10ks(cik, per_company)
        except requests.HTTPError as e:
            print(f"[fail] {ticker}: {e}")
            continue

        for f in filings:
            fiscal_year = f["report_date"][:4]
            stem = f"{ticker}_{fiscal_year}"
            html_path = RAW_DIR / f"{stem}.html"
            if html_path.exists():
                print(f"[have] {stem}")
                continue
            url = ARCHIVE_URL.format(cik=cik, acc=f["accession"].replace("-", ""), doc=f["primary_doc"])
            try:
                html = edgar.get(url).text
            except requests.HTTPError as e:
                print(f"[fail] {stem}: {e}")
                continue
            html_path.write_text(html, encoding="utf-8")
            meta = {"ticker": ticker, "cik": cik, "fiscal_year": fiscal_year, "url": url, **f}
            (RAW_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=2))
            print(f"[ok]   {stem}  ({len(html) / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*", default=[])
    ap.add_argument("--tickers-file", default=None)
    ap.add_argument("--per-company", type=int, default=1, help="how many recent 10-Ks per company")
    args = ap.parse_args()

    tickers = list(args.tickers)
    if args.tickers_file:
        with open(args.tickers_file) as fh:
            tickers += [line.split("#")[0].strip() for line in fh if line.split("#")[0].strip()]
    if not tickers:
        ap.error("give --tickers or --tickers-file")
    download(tickers, args.per_company)


if __name__ == "__main__":
    main()
