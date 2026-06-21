"""
strategy_b.py — Strategy B: Claude + Gemini (parallel, Stage 1) → DeepSeek (judge, Stage 2).

Stage 1 (parallel):
  - Claude receives all images + conversation + context → structured verdict via tool_use
  - Gemini receives all images + conversation + context → structured verdict via JSON schema

Stage 2:
  - DeepSeek receives both verdicts + context → final arbitrated verdict via function_call
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import time
from pathlib import Path

from schema import (
    RECORD_VERDICT_TOOL,
    RECORD_VERDICT_TOOL_OPENAI,
    validate_verdict,
    ValidationError,
)
from prompts_b import (
    build_gemini_verdict_prompt,
    build_deepseek_user_message,
    DEEPSEEK_JUDGE_SYSTEM,
)
from prompts import SYSTEM_PROMPT, build_user_message
from utils import (
    load_images_as_b64,
    get_requirements_for_object,
)
from claim_cache import get_cached_claim, set_cached_claim

GEMINI_MODEL = "gemini-2.5-flash"
DEEPSEEK_MODEL = "deepseek-chat"
CLAUDE_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 2048
CONCURRENCY = 3  # max parallel claim-slots; lower reduces rate-limit thundering-herd


# ---------------------------------------------------------------------------
# Client factories
# ---------------------------------------------------------------------------

def _make_anthropic_client():
    try:
        import anthropic
    except ImportError:
        raise ImportError("anthropic is not installed. Run: pip install anthropic")
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set.")
    return anthropic.Anthropic(api_key=api_key)


def _make_gemini_client():
    try:
        from google import genai
    except ImportError:
        raise ImportError("google-genai is not installed. Run: pip install google-genai")
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)


def _make_deepseek_client():
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai is not installed. Run: pip install openai")
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise EnvironmentError("DEEPSEEK_API_KEY environment variable is not set.")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

def _retry(fn, max_retries: int = 5, base_delay: float = 3.0):
    """Exponential-backoff retry with jitter for any callable."""
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (ValueError, TypeError, AttributeError, KeyError):
            raise
        except Exception as e:
            status = getattr(e, "status_code", None) or getattr(
                getattr(e, "response", None), "status_code", None
            )
            msg = str(e).lower()
            retriable = (
                "rate limit" in msg
                or "ratelimit" in msg
                or "429" in str(e)
                or "529" in str(e)
                or status in (429, 529, 503)
            )
            if retriable and attempt < max_retries:
                last_exc = e
                delay = base_delay * (2 ** attempt) + random.uniform(0, base_delay)
                print(f"[RETRY-B] Transient error, waiting {delay:.1f}s (attempt {attempt + 1}/{max_retries}): {e}")
                time.sleep(delay)
            else:
                raise
    raise last_exc


# ---------------------------------------------------------------------------
# Stage 1a — Claude structured verdict
# ---------------------------------------------------------------------------

def claude_analyze(
    images: list[dict],
    user_claim: str,
    claim_object: str,
    user_history: dict,
    evidence_requirements: list[dict],
    anthropic_client,
) -> dict | None:
    """
    Call Claude with all images and return a raw verdict dict via tool_use.
    Returns None if no tool_use block is returned.
    """
    user_msg = build_user_message(
        user_claim=user_claim,
        claim_object=claim_object,
        user_history=user_history,
        evidence_requirements=evidence_requirements,
        image_b64_list=images,
    )

    def _call():
        return anthropic_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            tools=[{**RECORD_VERDICT_TOOL, "cache_control": {"type": "ephemeral"}}],
            tool_choice={"type": "tool", "name": "record_verdict"},
            messages=[{"role": "user", "content": user_msg}],
        )

    response = _retry(_call)

    for block in response.content:
        if block.type == "tool_use" and block.name == "record_verdict":
            return block.input

    return None


# ---------------------------------------------------------------------------
# Stage 1b — Gemini structured verdict
# ---------------------------------------------------------------------------

def gemini_analyze(
    images: list[dict],
    user_claim: str,
    claim_object: str,
    gemini_client,
) -> dict | None:
    """
    Call Gemini with all images and return a raw verdict dict via JSON schema response.
    Returns None if the response cannot be parsed as a verdict dict.
    """
    from google.genai import types

    image_ids = [img["id"] for img in images]
    text_prompt = build_gemini_verdict_prompt(user_claim, claim_object, image_ids)

    # Build content parts: alternate image labels + image bytes
    parts = []
    for img in images:
        parts.append(types.Part.from_text(text=f"Image ID: {img['id']}"))
        image_bytes = base64.b64decode(img["data"])
        parts.append(
            types.Part.from_bytes(data=image_bytes, mime_type=img["media_type"])
        )
    parts.append(types.Part.from_text(text=text_prompt))

    def _call():
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=parts,
        )
        return response.text

    raw_text = _retry(_call)

    # Parse JSON from response
    try:
        # Strip markdown code fences if present
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError):
        print(f"[WARN-B] Gemini returned non-JSON: {raw_text[:200]}")
        return None


# ---------------------------------------------------------------------------
# Stage 2 — DeepSeek judge
# ---------------------------------------------------------------------------

def deepseek_judge(
    claude_verdict: dict,
    gemini_verdict: dict,
    user_claim: str,
    claim_object: str,
    image_ids: list[str],
    user_history: dict,
    evidence_requirements: list[dict],
    deepseek_client,
) -> dict | None:
    """
    Call DeepSeek with both verdicts and return the final arbitrated verdict dict.
    Uses OpenAI-compatible function calling to force structured output.
    Returns None if no function_call is returned.
    """
    user_message = build_deepseek_user_message(
        claude_verdict=claude_verdict,
        gemini_verdict=gemini_verdict,
        user_claim=user_claim,
        claim_object=claim_object,
        image_ids=image_ids,
        user_history=user_history,
        evidence_requirements=evidence_requirements,
    )

    def _call():
        return deepseek_client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            max_tokens=MAX_TOKENS,
            messages=[
                {"role": "system", "content": DEEPSEEK_JUDGE_SYSTEM},
                {"role": "user", "content": user_message},
            ],
            tools=[RECORD_VERDICT_TOOL_OPENAI],
            tool_choice={"type": "function", "function": {"name": "record_verdict"}},
        )

    response = _retry(_call)

    msg = response.choices[0].message
    if msg.tool_calls:
        return json.loads(msg.tool_calls[0].function.arguments)

    return None


# ---------------------------------------------------------------------------
# Per-claim synchronous analysis
# ---------------------------------------------------------------------------

def _safe_fallback(reason: str) -> dict:
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": reason,
        "risk_flags": ["manual_review_required"],
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": reason,
        "supporting_image_ids": ["none"],
        "valid_image": False,
        "severity": "unknown",
    }


def analyze_claim_sync_b(
    row: dict,
    user_history: dict[str, dict],
    all_requirements: list[dict],
    dataset_root: Path,
    anthropic_client,
    gemini_client,
    deepseek_client,
) -> dict:
    user_id = row["user_id"]
    image_paths_str = row["image_paths"]
    user_claim = row["user_claim"]
    claim_object = row["claim_object"]

    cached = get_cached_claim("b", row)
    if cached is not None:
        print(f"  [CACHE-B] {user_id} (cached)")
        return cached

    images = load_images_as_b64(image_paths_str, dataset_root)
    image_ids = [img["id"] for img in images]

    history = user_history.get(user_id, {
        "past_claim_count": 0, "accept_claim": 0, "manual_review_claim": 0,
        "rejected_claim": 0, "last_90_days_claim_count": 0,
        "history_flags": "none", "history_summary": "No history available.",
    })

    requirements = get_requirements_for_object(all_requirements, claim_object)

    # Stage 1a: Claude
    claude_raw = claude_analyze(
        images=images,
        user_claim=user_claim,
        claim_object=claim_object,
        user_history=history,
        evidence_requirements=requirements,
        anthropic_client=anthropic_client,
    )
    if claude_raw is None:
        print(f"[WARN-B] Claude returned no tool_use for {user_id}.")
        claude_raw = _safe_fallback("Claude (Strategy B Stage 1) returned no structured output.")

    # Stage 1b: Gemini
    if images:
        gemini_raw = gemini_analyze(images, user_claim, claim_object, gemini_client)
    else:
        gemini_raw = None

    if gemini_raw is None:
        print(f"[WARN-B] Gemini returned no verdict for {user_id}. Falling back to Claude-only.")
        gemini_raw = _safe_fallback("Gemini (Strategy B Stage 1) returned no structured output.")

    # Stage 2: DeepSeek arbitrates
    verdict_raw = deepseek_judge(
        claude_verdict=claude_raw,
        gemini_verdict=gemini_raw,
        user_claim=user_claim,
        claim_object=claim_object,
        image_ids=image_ids,
        user_history=history,
        evidence_requirements=requirements,
        deepseek_client=deepseek_client,
    )

    if verdict_raw is None:
        print(f"[WARN-B] DeepSeek returned no function_call for {user_id}. Using Claude verdict.")
        verdict_raw = claude_raw

    try:
        verdict = validate_verdict(verdict_raw, claim_object)
    except ValidationError as e:
        print(f"[WARN-B] Validation error for {user_id}: {e}. Using safe fallback.")
        verdict = validate_verdict(
            _safe_fallback(f"Validation error in Strategy B: {e}"),
            claim_object,
        )

    final_result = {
        "user_id": user_id,
        "image_paths": image_paths_str,
        "user_claim": user_claim,
        "claim_object": claim_object,
        **verdict,
    }
    set_cached_claim("b", row, final_result)
    return final_result


# ---------------------------------------------------------------------------
# Async pipeline
# ---------------------------------------------------------------------------

async def _analyze_async_b(
    row: dict,
    row_index: int,
    user_history: dict[str, dict],
    all_requirements: list[dict],
    dataset_root: Path,
    anthropic_client,
    gemini_client,
    deepseek_client,
    semaphore: asyncio.Semaphore,
) -> tuple[int, dict]:
    async with semaphore:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            analyze_claim_sync_b,
            row,
            user_history,
            all_requirements,
            dataset_root,
            anthropic_client,
            gemini_client,
            deepseek_client,
        )
    return row_index, result


async def run_pipeline_b(
    claims: list[dict],
    user_history: dict[str, dict],
    all_requirements: list[dict],
    dataset_root: Path,
) -> list[dict]:
    """Run Strategy B over all claims. Returns rows in original order."""
    anthropic_client = _make_anthropic_client()
    gemini_client = _make_gemini_client()
    deepseek_client = _make_deepseek_client()
    semaphore = asyncio.Semaphore(CONCURRENCY)

    tasks = [
        _analyze_async_b(
            row, idx, user_history, all_requirements,
            dataset_root, anthropic_client, gemini_client, deepseek_client, semaphore,
        )
        for idx, row in enumerate(claims)
    ]

    indexed: list[tuple[int, dict]] = []
    total = len(tasks)
    for i, coro in enumerate(asyncio.as_completed(tasks), 1):
        idx, result = await coro
        print(f"[{i}/{total}] Done (B): {result['user_id']} → {result['claim_status']}")
        indexed.append((idx, result))

    indexed.sort(key=lambda t: t[0])
    return [r for _, r in indexed]
