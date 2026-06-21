"""
arbitration.py — Per-claim arbitration between Strategy A and Strategy B results.

For each claim:
  - A and B agree on claim_status → use A's result (no extra API call)
  - A and B disagree → DeepSeek arbitrates between the two verdicts

DeepSeek client is initialised lazily — if all claims agree, zero extra API
calls are made.  Falls back to Strategy A on any arbitration failure.
"""

from __future__ import annotations

from pathlib import Path

from utils import get_requirements_for_object


_DEFAULT_HISTORY = {
    "past_claim_count": 0,
    "accept_claim": 0,
    "manual_review_claim": 0,
    "rejected_claim": 0,
    "last_90_days_claim_count": 0,
    "history_flags": "none",
    "history_summary": "No history available.",
}


def arbitrate_results(
    results_a: list[dict],
    results_b: list[dict],
    user_history: dict,
    all_requirements: list[dict],
) -> list[dict]:
    """
    Merge Strategy A and B results per claim using per-claim arbitration.

    Agreement  (A.claim_status == B.claim_status) → A's result passes through.
    Disagreement → DeepSeek receives both verdicts and returns the final answer.

    Returns results in the same order as the inputs.
    """
    from strategy_b import deepseek_judge, _make_deepseek_client
    from schema import validate_verdict, ValidationError

    agreed = 0
    disputed = 0
    final: list[dict] = []
    deepseek_client = None  # created only when the first dispute is found

    for idx, (a, b) in enumerate(zip(results_a, results_b)):
        user_id = a["user_id"]

        if a["claim_status"] == b["claim_status"]:
            agreed += 1
            print(f"  [AGREE]   {user_id}: {a['claim_status']!r}")
            final.append(a)
            continue

        # ── Disagreement: call DeepSeek ───────────────────────────────────────
        disputed += 1
        if deepseek_client is None:
            deepseek_client = _make_deepseek_client()

        user_claim = a["user_claim"]
        claim_object = a["claim_object"]
        image_paths_str = a["image_paths"]

        # Derive image IDs from the path string — no need to reload bytes
        image_ids = [
            Path(p.strip()).stem
            for p in image_paths_str.split(";")
            if p.strip()
        ]

        history = user_history.get(user_id, _DEFAULT_HISTORY)
        requirements = get_requirements_for_object(all_requirements, claim_object)

        print(
            f"  [DISPUTE] {user_id}: A={a['claim_status']!r} vs "
            f"B={b['claim_status']!r} → DeepSeek arbitrating..."
        )

        try:
            arbitrated_raw = deepseek_judge(
                claude_verdict=a,
                gemini_verdict=b,
                user_claim=user_claim,
                claim_object=claim_object,
                image_ids=image_ids,
                user_history=history,
                evidence_requirements=requirements,
                deepseek_client=deepseek_client,
            )
        except Exception as e:
            print(f"  [WARN] DeepSeek failed for {user_id}: {e}. Using Strategy A.")
            final.append(a)
            continue

        if arbitrated_raw is None:
            print(f"  [WARN] DeepSeek returned no verdict for {user_id}. Using Strategy A.")
            final.append(a)
            continue

        try:
            verdict = validate_verdict(arbitrated_raw, claim_object)
        except ValidationError as e:
            print(f"  [WARN] Arbitration verdict invalid for {user_id}: {e}. Using Strategy A.")
            final.append(a)
            continue

        result = {
            "user_id": user_id,
            "image_paths": image_paths_str,
            "user_claim": user_claim,
            "claim_object": claim_object,
            **verdict,
        }
        print(f"  [RESOLVED] {user_id}: → {result['claim_status']!r}")
        final.append(result)

    s = "s" if disputed != 1 else ""
    print(
        f"\n  Arbitration complete: {agreed} agreed, "
        f"{disputed} disputed ({disputed} DeepSeek call{s})"
    )
    return final
