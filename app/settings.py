"""Day 2 settings: retrieval, reranking and LLM provider. Read from .env."""
import os

import ingest.config  # noqa: F401  (loads .env)

# --- LLM provider -------------------------------------------------------------
# Both providers speak the OpenAI chat-completions protocol, so one client serves both.
PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "default_model": "gemini-3.8-flash",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-120b",
    },
}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_MODEL = os.getenv("LLM_MODEL") or PROVIDERS.get(LLM_PROVIDER, {}).get("default_model", "")
# "low" keeps Gemini's thinking short (faster, fewer tokens). Leave empty to use the model default.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
# Tried in order when the main model is overloaded (503) or rate-limited (429), e.g.
# LLM_FALLBACK_MODELS=gemini-3.1-flash-lite,gemini-3-flash
LLM_FALLBACK_MODELS = [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]

# --- Retrieval ----------------------------------------------------------------
CANDIDATES_PER_SEARCH = int(os.getenv("CANDIDATES_PER_SEARCH", "30"))  # from vector and from keyword search
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
TOP_K = int(os.getenv("TOP_K", "6"))  # chunks sent to the LLM
