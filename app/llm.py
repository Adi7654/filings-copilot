"""One small wrapper for chat completions, for Gemini or Groq (both OpenAI-compatible).

Usage:
    python -m app.llm --list-models      # see which model IDs your key can use
    python -m app.llm --probe            # try each Flash model and report which respond
    python -m app.llm "Say hi"           # quick test of your key and model
"""
import argparse
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache

from app.settings import (LLM_FALLBACK_MODELS, LLM_MODEL, LLM_PROVIDER, LLM_REASONING_EFFORT,
                          LLM_TEMPERATURE, PROVIDERS)


@dataclass
class LLMReply:
    text: str
    model: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None


@lru_cache(maxsize=2)
def client(max_retries: int = 4):
    from openai import OpenAI

    if LLM_PROVIDER not in PROVIDERS:
        sys.exit(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got '{LLM_PROVIDER}'")
    cfg = PROVIDERS[LLM_PROVIDER]
    key = os.getenv(cfg["key_env"])
    if not key:
        sys.exit(f"Set {cfg['key_env']} in .env (LLM_PROVIDER={LLM_PROVIDER})")
    # max_retries: the SDK backs off and retries on 429 rate limits and 5xx errors.
    return OpenAI(api_key=key, base_url=cfg["base_url"], max_retries=max_retries, timeout=120)


def _is_overloaded(err: Exception) -> bool:
    return getattr(err, "status_code", None) in {429, 500, 502, 503, 504}


def describe_error(err: Exception) -> str:
    """Status code plus the provider's own message, which says *why* (overloaded, quota, bad model...)."""
    code = getattr(err, "status_code", None)
    body = getattr(err, "body", None)
    msg = body.get("message") if isinstance(body, dict) else None
    if isinstance(body, list) and body and isinstance(body[0], dict):
        msg = body[0].get("error", {}).get("message")
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        msg = body["error"].get("message", msg)
    return f"{code or type(err).__name__}: {msg or err}"


def _complete(messages, model, temperature, max_retries=4):
    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if LLM_REASONING_EFFORT:
        kwargs["reasoning_effort"] = LLM_REASONING_EFFORT
    return client(max_retries).chat.completions.create(**kwargs)


def chat(messages: list[dict], model: str = LLM_MODEL, temperature: float = LLM_TEMPERATURE) -> LLMReply:
    """Call the main model; if it is overloaded or rate-limited, try LLM_FALLBACK_MODELS in order."""
    models = [model] + [m for m in LLM_FALLBACK_MODELS if m != model]
    t0 = time.perf_counter()
    for i, m in enumerate(models):
        try:
            # Fewer retries when a fallback is waiting, so we switch quickly.
            resp = _complete(messages, m, temperature, max_retries=4 if i == len(models) - 1 else 1)
            break
        except Exception as e:
            if i == len(models) - 1 or not _is_overloaded(e):
                raise RuntimeError(f"LLM call failed on {m} ({describe_error(e)})") from e
            print(f"[llm] {m} unavailable ({describe_error(e)}); trying {models[i + 1]}", file=sys.stderr)
    latency = (time.perf_counter() - t0) * 1000
    usage = resp.usage
    return LLMReply(
        text=(resp.choices[0].message.content or "").strip(),
        model=resp.model or m,
        latency_ms=latency,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
    )


def list_models() -> list[str]:
    return sorted(m.id.removeprefix("models/") for m in client().models.list())


def probe(names: list[str]) -> None:
    """Send a one-word prompt to each model once (no retries) and report what happens."""
    ping = [{"role": "user", "content": "Reply with the single word: ok"}]
    for name in names:
        t0 = time.perf_counter()
        try:
            _complete(ping, name, 0.0, max_retries=0)
            print(f"  OK    {name}  ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        except Exception as e:
            print(f"  FAIL  {name}  -> {describe_error(e)[:150]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", default="Reply with one short sentence: is this API key working?")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    print(f"Provider: {LLM_PROVIDER} | Model: {LLM_MODEL} | Fallbacks: {LLM_FALLBACK_MODELS or 'none'}")
    if a.list_models or a.probe:
        names = list_models()
        flash = [n for n in names if "flash" in n.lower() and not any(x in n.lower() for x in ("image", "tts", "audio", "live", "embedding"))]
        if a.list_models:
            print("\n".join(flash or names))
        else:
            print(f"Probing {len(flash)} Flash models (one request each)...")
            probe(flash or names)
    else:
        try:
            r = chat([{"role": "user", "content": a.prompt}])
        except RuntimeError as e:
            sys.exit(str(e))
        print(f"{r.text}\n\n({r.model}, {r.latency_ms:.0f} ms, {r.input_tokens} in / {r.output_tokens} out tokens)")
