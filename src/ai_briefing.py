"""Shared Gemini helpers: client creation, retry logic and the offline fallback text."""

import os
import time

from src.config import DEFAULT_MODEL

try:
    from google import genai

    HAS_GENAI = True
except ImportError:  # the project still runs offline without the SDK
    genai = None
    HAS_GENAI = False

RETRYABLE_CODES = ("503", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "429")


def get_client(api_key=None):
    """Return (client, error_message). Falls back to the GEMINI_API_KEY env var."""
    if not HAS_GENAI:
        return None, "google-genai package not installed. Run: pip install google-genai"

    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None, "No API key provided."

    try:
        return genai.Client(api_key=api_key), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def offline_briefing(stock_name, gap_pct):
    """Deterministic placeholder briefing used when no live API call is made."""
    direction = "premium" if gap_pct > 0 else "discount"
    return (
        f"Offline Insight: {stock_name} ADR-implied price shows a "
        f"{abs(gap_pct):.2f}% {direction} versus its NSE close, "
        f"consistent with overnight US trading flow and FX movement."
    )


def call_with_retry(client, prompt, model=DEFAULT_MODEL, max_retries=3, config=None):
    """
    Call Gemini with exponential backoff on 503 / 429 / rate-limit errors.
    Returns the response text, or None if every attempt failed (callers
    decide what fallback to use, so the pipeline never crashes).
    """
    for attempt in range(max_retries):
        try:
            kwargs = {"model": model, "contents": prompt}
            if config is not None:
                kwargs["config"] = config
            response = client.models.generate_content(**kwargs)
            text = (response.text or "").strip()
            return text or None
        except Exception as e:  # noqa: BLE001
            if any(code in str(e) for code in RETRYABLE_CODES):
                wait = (2 ** attempt) * 2  # 2s, 4s, 8s ...
                print(f"Server busy / rate limited. Retrying in {wait}s "
                      f"(attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait)
            else:
                print(f"Non-retryable API error: {e}")
                break
    return None
