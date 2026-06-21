"""
liveness.py — API key liveness checks for all three providers.

Each function makes the cheapest possible real API call to verify a key is valid
and the required model is accessible. Returns (ok: bool, message: str).

Results of successful checks are cached on disk (keyed by SHA-256 of the API key
value) for CACHE_TTL_SECONDS so repeated pipeline runs don't re-ping the APIs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

# Module-level optional imports so patch("liveness.anthropic") etc. work in tests.
try:
    import anthropic
except ImportError:
    anthropic = None  # type: ignore[assignment]

try:
    from google import genai
except ImportError:
    genai = None  # type: ignore[assignment]

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Liveness result cache
# ---------------------------------------------------------------------------

CACHE_TTL_SECONDS = 3600  # 1 hour


def _get_cache_path() -> Path:
    cache_dir = Path.home() / ".cache" / "hackerrank_orchestrate"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "liveness.json"


def _key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:24]


def _load_cache() -> dict:
    try:
        with open(_get_cache_path(), encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _is_cache_valid(provider: str, api_key: str) -> bool:
    if not api_key:
        return False
    entry = _load_cache().get(provider)
    if not entry:
        return False
    if entry.get("key_hash") != _key_hash(api_key):
        return False  # key value changed
    if not entry.get("ok"):
        return False  # last check failed — always re-verify
    return (time.time() - entry.get("ts", 0)) < CACHE_TTL_SECONDS


def _update_cache(provider: str, api_key: str, ok: bool) -> None:
    if not api_key:
        return
    try:
        cache_file = _get_cache_path()
        cache = _load_cache()
        cache[provider] = {"key_hash": _key_hash(api_key), "ok": ok, "ts": time.time()}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except OSError:
        pass  # non-fatal: skip caching if write fails


# ---------------------------------------------------------------------------
# Per-provider checks
# ---------------------------------------------------------------------------

def check_anthropic(api_key: str) -> tuple[bool, str]:
    """Verify ANTHROPIC_API_KEY by sending a 1-token message to claude-sonnet-4-6."""
    if anthropic is None:
        return False, "anthropic package not installed (pip install anthropic)"

    if not api_key:
        return False, "ANTHROPIC_API_KEY is empty"

    try:
        client = anthropic.Anthropic(api_key=api_key)
        client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1,
            messages=[{"role": "user", "content": "ping"}],
        )
        return True, "OK"
    except anthropic.AuthenticationError:
        return False, "Invalid API key (AuthenticationError)"
    except anthropic.PermissionDeniedError:
        return False, "Key does not have access to claude-sonnet-4-6 (PermissionDeniedError)"
    except anthropic.RateLimitError:
        return True, "OK (rate-limited, but key is valid)"
    except Exception as e:
        return False, f"Unexpected error: {str(e)[:120]}"


def check_google(api_key: str) -> tuple[bool, str]:
    """Verify GOOGLE_API_KEY by sending a 1-token request to gemini-2.5-flash."""
    if genai is None:
        return False, "google-genai package not installed (pip install google-genai)"

    if not api_key:
        return False, "GOOGLE_API_KEY is empty"

    try:
        client = genai.Client(api_key=api_key)
        client.models.generate_content(
            model="gemini-2.5-flash",
            contents="ping",
        )
        return True, "OK"
    except Exception as e:
        msg = str(e)
        if "API_KEY_INVALID" in msg or "401" in msg or "403" in msg or "INVALID_ARGUMENT" in msg:
            return False, f"Invalid or unauthorized API key: {msg[:120]}"
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            return True, "OK (rate-limited, but key is valid)"
        return False, f"Unexpected error: {msg[:120]}"


def check_deepseek(api_key: str) -> tuple[bool, str]:
    """Verify DEEPSEEK_API_KEY by sending a 1-token chat completion to deepseek-chat."""
    if OpenAI is None:
        return False, "openai package not installed (pip install openai)"

    if not api_key:
        return False, "DEEPSEEK_API_KEY is empty"

    try:
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        client.chat.completions.create(
            model="deepseek-chat",
            max_tokens=1,
            messages=[{"role": "user", "content": "ping"}],
        )
        return True, "OK"
    except Exception as e:
        msg = str(e)
        if "401" in msg or "403" in msg or "Authentication" in msg or "Unauthorized" in msg:
            return False, f"Invalid or unauthorized API key: {msg[:120]}"
        if "429" in msg or "rate" in msg.lower():
            return True, "OK (rate-limited, but key is valid)"
        return False, f"Unexpected error: {msg[:120]}"


# ---------------------------------------------------------------------------
# Unified check runner
# ---------------------------------------------------------------------------

def run_liveness_checks(
    *,
    check_anthropic_key: bool = True,
    check_google_key: bool = True,
    check_deepseek_key: bool = True,
) -> dict[str, tuple[bool, str]]:
    """
    Run liveness checks for the specified providers.
    Skips the API ping if a cached OK result exists for the same key value.
    Returns a dict: {provider_name: (ok, message)}.
    """
    results: dict[str, tuple[bool, str]] = {}

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    google_key = os.environ.get("GOOGLE_API_KEY", "")
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "")

    if check_anthropic_key:
        if _is_cache_valid("anthropic", anthropic_key):
            print("  Checking ANTHROPIC_API_KEY (claude-sonnet-4-6)...  ✅ (cached)")
            results["anthropic"] = (True, "OK (cached)")
        else:
            print("  Checking ANTHROPIC_API_KEY (claude-sonnet-4-6)...", end=" ", flush=True)
            ok, msg = check_anthropic(anthropic_key)
            results["anthropic"] = (ok, msg)
            print("✅" if ok else f"❌  {msg}")
            if ok:
                _update_cache("anthropic", anthropic_key, True)

    if check_google_key:
        if _is_cache_valid("google", google_key):
            print("  Checking GOOGLE_API_KEY (gemini-2.5-flash)...      ✅ (cached)")
            results["google"] = (True, "OK (cached)")
        else:
            print("  Checking GOOGLE_API_KEY (gemini-2.5-flash)...", end=" ", flush=True)
            ok, msg = check_google(google_key)
            results["google"] = (ok, msg)
            print("✅" if ok else f"❌  {msg}")
            if ok:
                _update_cache("google", google_key, True)

    if check_deepseek_key:
        if _is_cache_valid("deepseek", deepseek_key):
            print("  Checking DEEPSEEK_API_KEY (deepseek-chat)...        ✅ (cached)")
            results["deepseek"] = (True, "OK (cached)")
        else:
            print("  Checking DEEPSEEK_API_KEY (deepseek-chat)...", end=" ", flush=True)
            ok, msg = check_deepseek(deepseek_key)
            results["deepseek"] = (ok, msg)
            print("✅" if ok else f"❌  {msg}")
            if ok:
                _update_cache("deepseek", deepseek_key, True)

    return results


def strategy_a_ready(results: dict[str, tuple[bool, str]]) -> bool:
    """True if all keys required for Strategy A are live."""
    return results.get("anthropic", (False, ""))[0]


def strategy_b_ready(results: dict[str, tuple[bool, str]]) -> bool:
    """True if all keys required for Strategy B are live."""
    return (
        results.get("anthropic", (False, ""))[0]
        and results.get("google", (False, ""))[0]
        and results.get("deepseek", (False, ""))[0]
    )
