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
    finish_reason: str | None = None   # "length" = cut off by the token cap


def parse_model(spec: str) -> tuple[str, str]:
    """'groq:openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b'); plain names use LLM_PROVIDER.

    Lets fallback lists and eval settings mix providers, e.g. a Gemini model backed up by Groq.
    """
    prefix, sep, rest = spec.partition(":")
    if sep and prefix.lower() in PROVIDERS:
        return prefix.lower(), rest
    return LLM_PROVIDER, spec


@lru_cache(maxsize=8)
def client(max_retries: int = 4, provider: str = LLM_PROVIDER):
    from openai import OpenAI

    if provider not in PROVIDERS:
        sys.exit(f"Provider must be one of {sorted(PROVIDERS)}, got '{provider}'")
    cfg = PROVIDERS[provider]
    key = os.getenv(cfg["key_env"])
    if not key:
        sys.exit(f"Set {cfg['key_env']} in .env (needed for provider '{provider}')")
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


_NO_REASONING_EFFORT: set[str] = set()   # models that rejected the setting; not sent to them again


def _complete(messages, model, temperature, max_retries=4, json_mode=False, max_tokens=None,
              reasoning_effort=None):
    """reasoning_effort: None = use LLM_REASONING_EFFORT; "" = don't send; else that value
    (e.g. "none" turns off a thinking model's private reasoning, so the whole budget goes to the answer)."""
    provider, name = parse_model(model)
    kwargs = {"model": name, "messages": messages, "temperature": temperature}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens   # some free tiers cap output tokens per minute (e.g. 1,000)
    effort = LLM_REASONING_EFFORT if reasoning_effort is None else reasoning_effort
    if effort and model not in _NO_REASONING_EFFORT:
        kwargs["reasoning_effort"] = effort
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        return client(max_retries, provider).chat.completions.create(**kwargs)
    except Exception as e:
        # Some models (e.g. several on Groq) don't accept reasoning_effort: retry once without it.
        if "reasoning_effort" in kwargs and getattr(e, "status_code", None) == 400 and "reasoning_effort" in str(e):
            _NO_REASONING_EFFORT.add(model)
            kwargs.pop("reasoning_effort")
            return client(max_retries, provider).chat.completions.create(**kwargs)
        # Groq rejects output that fails its JSON check; retry as plain text (the caller parses the JSON).
        if json_mode and getattr(e, "status_code", None) == 400 and "json" in str(e).lower():
            kwargs.pop("response_format", None)
            return client(max_retries, provider).chat.completions.create(**kwargs)
        raise


def chat(messages: list[dict], model: str = LLM_MODEL, temperature: float = LLM_TEMPERATURE,
         fallbacks: list[str] | None = None, json_mode: bool = False, max_tokens: int | None = None,
         reasoning_effort: str | None = None) -> LLMReply:
    """Call the main model; if it is overloaded or rate-limited, try the fallback models in order.

    Model names may carry a provider prefix ("groq:openai/gpt-oss-120b"); see parse_model.
    """
    fallbacks = LLM_FALLBACK_MODELS if fallbacks is None else fallbacks
    models = [model] + [m for m in fallbacks if m != model]
    t0 = time.perf_counter()
    for i, m in enumerate(models):
        try:
            # Fewer retries when a fallback is waiting, so we switch quickly.
            resp = _complete(messages, m, temperature, max_retries=4 if i == len(models) - 1 else 1,
                             json_mode=json_mode, max_tokens=max_tokens, reasoning_effort=reasoning_effort)
            break
        except Exception as e:
            if i == len(models) - 1 or not _is_overloaded(e):
                raise RuntimeError(f"LLM call failed on {m} ({describe_error(e)})") from e
            print(f"[llm] {m} unavailable ({describe_error(e)}); trying {models[i + 1]}", file=sys.stderr)
    latency = (time.perf_counter() - t0) * 1000
    usage = resp.usage
    return LLMReply(
        text=(resp.choices[0].message.content or "").strip(),
        finish_reason=getattr(resp.choices[0], "finish_reason", None),
        model=m if ":" in m else (resp.model or m),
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
        not_chat = ("image", "tts", "audio", "live", "embedding", "whisper", "orpheus", "guard", "safeguard")
        chat_models = [n for n in names if not any(x in n.lower() for x in not_chat)]
        # Gemini lists many models; keep its Flash family. Other providers: all chat models.
        flash = [n for n in chat_models if "flash" in n.lower()] if LLM_PROVIDER == "gemini" else chat_models
        if a.list_models:
            print("\n".join(flash or names))
        else:
            print(f"Probing {len(flash)} chat models (one request each)...")
            probe(flash or names)
    else:
        try:
            r = chat([{"role": "user", "content": a.prompt}])
        except RuntimeError as e:
            sys.exit(str(e))
        print(f"{r.text}\n\n({r.model}, {r.latency_ms:.0f} ms, {r.input_tokens} in / {r.output_tokens} out tokens)")
