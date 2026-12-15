"""Shared helpers for the evaluation scripts: paths, settings, JSONL files, paced JSON LLM calls."""
import json
import os
import re
import sys
import time
from pathlib import Path

from app import llm
from app.companies import ALIASES
from app.settings import LLM_FALLBACK_MODELS, LLM_MODEL
from ingest.config import ROOT

EVAL_DIR = ROOT / "evals"
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"     # the eval set (commit this)
RESULTS_DIR = EVAL_DIR / "results"                # summaries (commit these)
CACHE_DIR = EVAL_DIR / "cache"                    # per-question raw outputs (resumable, not committed)
for d in (RESULTS_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Which models write questions and judge answers. Free tiers limit requests per model per day,
# so these can differ from the app's model, and may use another provider: "groq:openai/gpt-oss-120b".
EVAL_GEN_MODEL = os.getenv("EVAL_GEN_MODEL") or LLM_MODEL
EVAL_JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL") or LLM_MODEL
EVAL_FALLBACK_MODELS = [m.strip() for m in os.getenv("EVAL_FALLBACK_MODELS", "").split(",") if m.strip()] \
    or LLM_FALLBACK_MODELS
# Seconds between LLM calls, to stay under per-minute limits (15 requests/min -> 4 s).
EVAL_CALL_INTERVAL_S = float(os.getenv("EVAL_CALL_INTERVAL_S", "4"))
# Cap on the judge's reply length. Groq's free tier limits some models (e.g. Qwen) to 1,000 output
# tokens per minute, and rejects any request that *might* exceed it.
EVAL_JUDGE_MAX_TOKENS = int(os.getenv("EVAL_JUDGE_MAX_TOKENS", "900"))
# Thinking models (e.g. Qwen) can spend the whole output cap reasoning privately and return an empty
# reply. "none" turns that off for the judge; models that don't accept it simply ignore the setting.
EVAL_JUDGE_REASONING_EFFORT = os.getenv("EVAL_JUDGE_REASONING_EFFORT", "none")
# Judge fallbacks. Empty by default: one consistent judge matters more than finishing in one go.
EVAL_JUDGE_FALLBACK_MODELS = [m.strip() for m in os.getenv("EVAL_JUDGE_FALLBACK_MODELS", "").split(",") if m.strip()]


def company_name(ticker: str) -> str:
    return ALIASES.get(ticker, [ticker])[0]


# --- JSONL -------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- LLM calls that return JSON ------------------------------------------------------------------
_last_call = 0.0


def pace() -> None:
    """Sleep so consecutive LLM calls are at least EVAL_CALL_INTERVAL_S apart."""
    global _last_call
    wait = EVAL_CALL_INTERVAL_S - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating ```json fences or text around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


class BadJSONError(ValueError):
    """The model returned unparseable JSON twice for the same request."""


def json_chat(system: str, user: str, model: str, max_tokens: int | None = None,
              fallbacks: list[str] | None = None, reasoning_effort: str | None = None) -> dict:
    """Paced LLM call that must return a JSON object; one retry if the JSON is malformed.

    The returned dict has "_model": the model that actually answered (a fallback may have).
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(2):
        pace()
        reply = llm.chat(messages, model=model, temperature=0.2, json_mode=True, max_tokens=max_tokens,
                         reasoning_effort=reasoning_effort,
                         fallbacks=EVAL_FALLBACK_MODELS if fallbacks is None else fallbacks)
        try:
            return {**parse_json(reply.text), "_model": reply.model}
        except (json.JSONDecodeError, ValueError):
            if attempt == 1:
                why = " (cut off by the token cap)" if reply.finish_reason == "length" else ""
                raise BadJSONError(f"{reply.model} returned invalid JSON twice{why}: {reply.text[:150]!r}")
            print("  (malformed JSON from model, retrying once)", file=sys.stderr)
    raise AssertionError("unreachable")


def stopped_early(err: Exception) -> None:
    print(f"\nStopped early: {err}\nProgress is saved. Run the same command later (for example after the "
          "daily quota resets) and it continues where it stopped.", file=sys.stderr)
