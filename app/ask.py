"""Ask a question from the terminal.

Usage:
    python -m app.ask "What supply-chain risks do Apple and Dell report?"
    python -m app.ask "How does Microsoft describe AI competition?" --show-sources
    python -m app.ask "Risks from China" --tickers AAPL NKE --k 8
"""
import argparse
import sys
import textwrap

from app.rag import answer
from app.settings import TOP_K

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--fiscal-year", type=int)
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--show-sources", action="store_true", help="print a snippet of every source")
    a = ap.parse_args()

    try:
        r = answer(a.question, k=a.k, tickers=a.tickers, fiscal_year=a.fiscal_year)
    except RuntimeError as e:  # LLM errors, already described in one line
        sys.exit(f"\n{e}\nTip: python -m app.llm --probe shows which models are responding.")

    print("\n" + r["answer"] + "\n")
    print("Companies detected:", ", ".join(r["companies"]) or "none (searched all)")
    print("Searched for:", r["search_query"])
    print("Sources:")
    for s in r["sources"]:
        mark = "*" if s["cited"] else " "
        print(f" {mark}[{s['n']}] {s['ticker']} FY{s['fiscal_year']} Item {s['item']} ({s['section']})"
              f"  rerank={s['rerank_score']}")
        if a.show_sources:
            print(textwrap.indent(textwrap.fill(s["snippet"], 100), "      "))
    print("(* = cited in the answer)")
    t, u = r["timings_ms"], r["usage"] or {}
    print(f"\nTiming: embed {t['embed_ms']} ms | search {t['search_ms']} ms | rerank {t['rerank_ms']} ms | "
          f"LLM {t['llm_ms']} ms | total {t['total_ms']} ms")
    print(f"Model: {r['model']} | tokens in/out: {u.get('input_tokens')}/{u.get('output_tokens')}")
