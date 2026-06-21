"""
pipeline.py — Core async pipeline. analyze_claim() makes a single Claude API call
per claim with all images inline and returns a validated verdict dict.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import anthropic

from schema import RECORD_VERDICT_TOOL, validate_verdict, ValidationError
from prompts import SYSTEM_PROMPT, build_user_message
from utils import (
    load_images_as_b64,
    get_requirements_for_object,
    retry_with_backoff,
)
from claim_cache import get_cached_claim, set_cached_claim

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 2048  # 1024 was too low; tool JSON + justification fields can exceed it
CONCURRENCY = 3  # max parallel Claude calls; lower reduces rate-limit thundering-herd
BATCH_POLL_INTERVAL = 15  # seconds between batch status polls
BATCH_MAX_WAIT = 3600  # give up after 1 hour


# Prompt-caching wrappers: identical across all claims → cached after first call.
# Reduces input token cost by ~90% for cached bytes on repeated calls.
_SYSTEM_CACHED = [{"type": "text", "text": None, "cache_control": {"type": "ephemeral"}}]
_TOOL_CACHED: list[dict] = []  # filled lazily on first use


def _get_system_cached():
    """Return system prompt as a cache_control block (evaluated once)."""
    if _SYSTEM_CACHED[0]["text"] is None:
        _SYSTEM_CACHED[0]["text"] = SYSTEM_PROMPT
    return _SYSTEM_CACHED


def _get_tools_cached():
    """Return tools list with cache_control on the last (and only) tool."""
    if not _TOOL_CACHED:
        _TOOL_CACHED.append({**RECORD_VERDICT_TOOL, "cache_control": {"type": "ephemeral"}})
    return _TOOL_CACHED


def _safe_fallback_raw() -> dict:
    """Raw fallback verdict dict used when the model produces no usable output."""
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "Automated review failed to produce a verdict.",
        "risk_flags": ["manual_review_required"],
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "Automated review failed to produce a verdict.",
        "supporting_image_ids": ["none"],
        "valid_image": False,
        "severity": "unknown",
    }


def _make_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set.")
    return anthropic.Anthropic(api_key=api_key)


def analyze_claim_sync(
    row: dict,
    user_history: dict[str, dict],
    all_requirements: list[dict],
    dataset_root: Path,
    client: anthropic.Anthropic,
) -> dict:
    """
    Synchronous version of analyze_claim. Builds messages, calls Claude,
    extracts tool-use result, validates, and returns a complete output row.
    """
    user_id = row["user_id"]
    image_paths_str = row["image_paths"]
    user_claim = row["user_claim"]
    claim_object = row["claim_object"]

    cached = get_cached_claim("a", row)
    if cached is not None:
        print(f"  [CACHE-A] {user_id} (cached)")
        return cached

    # Load images
    images = load_images_as_b64(image_paths_str, dataset_root)

    # Get user history (fallback to empty if unknown user)
    history = user_history.get(user_id, {
        "past_claim_count": 0, "accept_claim": 0, "manual_review_claim": 0,
        "rejected_claim": 0, "last_90_days_claim_count": 0,
        "history_flags": "none", "history_summary": "No history available.",
    })

    # Get applicable evidence requirements
    requirements = get_requirements_for_object(all_requirements, claim_object)

    # Build messages
    user_content = build_user_message(
        user_claim=user_claim,
        claim_object=claim_object,
        user_history=history,
        evidence_requirements=requirements,
        image_b64_list=images,
    )

    def _call():
        return client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=_get_system_cached(),
            tools=_get_tools_cached(),
            tool_choice={"type": "tool", "name": "record_verdict"},
            messages=[{"role": "user", "content": user_content}],
        )

    response = retry_with_backoff(_call)

    # Extract tool_use block
    verdict_raw = None
    for block in response.content:
        if block.type == "tool_use" and block.name == "record_verdict":
            verdict_raw = block.input
            break

    if verdict_raw is None:
        print(f"[WARN] No tool_use block for {user_id}. Using safe fallback.")
        verdict_raw = _safe_fallback_raw()

    # Validate and normalise
    try:
        verdict = validate_verdict(verdict_raw, claim_object)
    except ValidationError as e:
        print(f"[WARN] Validation error for {user_id}: {e}. Using safe fallback.")
        verdict = {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": f"Validation error: {e}",
            "risk_flags": "manual_review_required",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": "Automated review failed validation.",
            "supporting_image_ids": "none",
            "valid_image": False,
            "severity": "unknown",
        }

    # Merge passthrough fields from input row
    result = {
        "user_id": user_id,
        "image_paths": image_paths_str,
        "user_claim": user_claim,
        "claim_object": claim_object,
        **verdict,
    }
    set_cached_claim("a", row, result)
    return result


async def analyze_claim_async(
    row: dict,
    row_index: int,
    user_history: dict[str, dict],
    all_requirements: list[dict],
    dataset_root: Path,
    client: anthropic.Anthropic,
    semaphore: asyncio.Semaphore,
) -> tuple[int, dict]:
    """
    Async wrapper that acquires the semaphore before making the API call.
    Returns (row_index, result) so order can be restored by index rather than
    by key lookup — avoids breakage if any two rows share the same user_id+image_paths.
    """
    async with semaphore:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            analyze_claim_sync,
            row,
            user_history,
            all_requirements,
            dataset_root,
            client,
        )
    return row_index, result


async def run_pipeline(
    claims: list[dict],
    user_history: dict[str, dict],
    all_requirements: list[dict],
    dataset_root: Path,
) -> list[dict]:
    """
    Run the full async pipeline over all claim rows.
    Returns a list of output row dicts in the same order as claims.
    """
    client = _make_client()
    semaphore = asyncio.Semaphore(CONCURRENCY)

    tasks = [
        analyze_claim_async(
            row, idx, user_history, all_requirements, dataset_root, client, semaphore
        )
        for idx, row in enumerate(claims)
    ]

    indexed_results: list[tuple[int, dict]] = []
    total = len(tasks)
    for i, coro in enumerate(asyncio.as_completed(tasks), 1):
        idx, result = await coro
        print(f"[{i}/{total}] Done: {result['user_id']} → {result['claim_status']}")
        indexed_results.append((idx, result))

    # Restore original order using the carried index — safe even with duplicate keys
    indexed_results.sort(key=lambda t: t[0])
    return [r for _, r in indexed_results]


def run_pipeline_batch(
    claims: list[dict],
    user_history: dict,
    all_requirements: list[dict],
    dataset_root: Path,
) -> list[dict]:
    """
    Run Strategy A using the Anthropic Message Batches API.

    Benefits over the real-time async pipeline:
      - 50% cost reduction (Batch API pricing)
      - No rate-limit pressure — requests are server-side queued
      - Prompt-caching still applies (system + tools marked ephemeral)

    Checks the claim cache first; only claims with no cached result are
    sent to the batch.  Results are returned in the same order as `claims`.
    """
    client = _make_client()
    total = len(claims)
    results: list[dict] = [{}] * total
    uncached_indices: list[int] = []

    # ── 1. Serve from cache where possible ───────────────────────────────────
    for idx, row in enumerate(claims):
        cached = get_cached_claim("a", row)
        if cached is not None:
            print(f"  [CACHE-A] {row['user_id']} (cached)")
            results[idx] = cached
        else:
            uncached_indices.append(idx)

    if not uncached_indices:
        print("  All claims served from cache — no batch needed.")
        return results

    n_batch = len(uncached_indices)
    print(f"  Submitting {n_batch}/{total} uncached claims to Anthropic Batch API...")

    # ── 2. Build batch requests ───────────────────────────────────────────────
    batch_requests = []
    for idx in uncached_indices:
        row = claims[idx]
        user_id = row["user_id"]
        image_paths_str = row["image_paths"]
        user_claim = row["user_claim"]
        claim_object = row["claim_object"]

        images = load_images_as_b64(image_paths_str, dataset_root)
        history = user_history.get(user_id, {
            "past_claim_count": 0, "accept_claim": 0, "manual_review_claim": 0,
            "rejected_claim": 0, "last_90_days_claim_count": 0,
            "history_flags": "none", "history_summary": "No history available.",
        })
        reqs = get_requirements_for_object(all_requirements, claim_object)
        user_content = build_user_message(
            user_claim=user_claim,
            claim_object=claim_object,
            user_history=history,
            evidence_requirements=reqs,
            image_b64_list=images,
        )
        batch_requests.append({
            "custom_id": f"claim-{idx}",
            "params": {
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "system": _get_system_cached(),
                "tools": _get_tools_cached(),
                "tool_choice": {"type": "tool", "name": "record_verdict"},
                "messages": [{"role": "user", "content": user_content}],
            },
        })

    # ── 3. Submit ─────────────────────────────────────────────────────────────
    batch = client.messages.batches.create(requests=batch_requests)
    print(f"  Batch {batch.id} submitted (status: {batch.processing_status})")

    # ── 4. Poll until complete ────────────────────────────────────────────────
    waited = 0
    while batch.processing_status != "ended":
        time.sleep(BATCH_POLL_INTERVAL)
        waited += BATCH_POLL_INTERVAL
        batch = client.messages.batches.retrieve(batch.id)
        counts = batch.request_counts
        print(
            f"  [{waited}s] Batch {batch.id}: "
            f"{counts.processing} processing / "
            f"{counts.succeeded} succeeded / "
            f"{counts.errored} errored"
        )
        if waited >= BATCH_MAX_WAIT:
            raise RuntimeError(
                f"Batch {batch.id} did not complete within {BATCH_MAX_WAIT}s. "
                "Re-run with --no-batch to use the real-time pipeline."
            )

    # ── 5. Process results ────────────────────────────────────────────────────
    done = 0
    for result in client.messages.batches.results(batch.id):
        idx = int(result.custom_id.split("-")[1])
        row = claims[idx]
        user_id = row["user_id"]
        claim_object = row["claim_object"]

        if result.result.type == "succeeded":
            response = result.result.message
            verdict_raw = None
            for block in response.content:
                if block.type == "tool_use" and block.name == "record_verdict":
                    verdict_raw = block.input
                    break
            if verdict_raw is None:
                print(f"[WARN] No tool_use in batch result for {user_id}. Using fallback.")
                verdict_raw = _safe_fallback_raw()
        else:
            err = getattr(result.result, "error", result.result.type)
            print(f"[WARN] Batch error for {user_id}: {err}. Using fallback.")
            verdict_raw = _safe_fallback_raw()

        try:
            verdict = validate_verdict(verdict_raw, claim_object)
        except ValidationError as e:
            print(f"[WARN] Validation error for {user_id}: {e}. Using fallback.")
            verdict = validate_verdict(_safe_fallback_raw(), claim_object)

        final_result = {
            "user_id": user_id,
            "image_paths": row["image_paths"],
            "user_claim": row["user_claim"],
            "claim_object": claim_object,
            **verdict,
        }
        set_cached_claim("a", row, final_result)
        results[idx] = final_result
        done += 1
        print(f"  [{done}/{n_batch}] Done (batch): {user_id} → {final_result['claim_status']}")

    return results
