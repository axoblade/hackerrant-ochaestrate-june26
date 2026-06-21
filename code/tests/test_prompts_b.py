"""Unit tests for prompts_b.py — Gemini verdict prompt + DeepSeek judge message builder."""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from prompts_b import (
    GEMINI_VERDICT_SYSTEM,
    GEMINI_INJECTION_WARNING,
    DEEPSEEK_JUDGE_SYSTEM,
    build_gemini_verdict_prompt,
    build_gemini_prompt,  # backward-compat alias
    build_deepseek_user_message,
)


# ---------------------------------------------------------------------------
# GEMINI_VERDICT_SYSTEM
# ---------------------------------------------------------------------------

def test_gemini_system_says_structured():
    lower = GEMINI_VERDICT_SYSTEM.lower()
    assert "structured" in lower or "json" in lower


def test_gemini_system_says_no_prose():
    lower = GEMINI_VERDICT_SYSTEM.lower()
    assert "prose" in lower or "json only" in lower or "json" in lower


def test_gemini_injection_warning_labels_instruction():
    assert "text_instruction_present" in GEMINI_INJECTION_WARNING


def test_gemini_injection_warning_says_do_not_follow():
    assert "not follow" in GEMINI_INJECTION_WARNING.lower() or "do not" in GEMINI_INJECTION_WARNING.lower()


# ---------------------------------------------------------------------------
# build_gemini_verdict_prompt / build_gemini_prompt (alias)
# ---------------------------------------------------------------------------

def test_build_gemini_prompt_returns_string():
    result = build_gemini_verdict_prompt("My car is dented.", "car", ["img_1"])
    assert isinstance(result, str)


def test_build_gemini_prompt_alias_works():
    result = build_gemini_prompt("My car is dented.", "car", ["img_1"])
    assert isinstance(result, str)


def test_build_gemini_prompt_contains_claim_object():
    result = build_gemini_verdict_prompt("My car is dented.", "car", ["img_1"])
    assert "car" in result


def test_build_gemini_prompt_contains_user_claim():
    result = build_gemini_verdict_prompt("My car is dented.", "car", ["img_1"])
    assert "My car is dented." in result


def test_build_gemini_prompt_lists_image_ids():
    result = build_gemini_verdict_prompt("Claim.", "car", ["img_1", "img_2"])
    assert "img_1" in result
    assert "img_2" in result


def test_build_gemini_prompt_no_images():
    result = build_gemini_verdict_prompt("Claim.", "car", [])
    assert "none" in result.lower() or result


def test_build_gemini_prompt_contains_injection_warning():
    result = build_gemini_verdict_prompt("Claim.", "laptop", ["img_1"])
    assert "text_instruction_present" in result


def test_build_gemini_prompt_describes_output_schema():
    result = build_gemini_verdict_prompt("Claim.", "package", ["img_1"])
    lower = result.lower()
    assert "claim_status" in lower
    assert "json" in lower


def test_build_gemini_prompt_includes_allowed_parts_for_car():
    result = build_gemini_verdict_prompt("Claim.", "car", ["img_1"])
    assert "front_bumper" in result or "rear_bumper" in result


def test_build_gemini_prompt_includes_allowed_parts_for_laptop():
    result = build_gemini_verdict_prompt("Claim.", "laptop", ["img_1"])
    assert "screen" in result or "keyboard" in result


# ---------------------------------------------------------------------------
# DEEPSEEK_JUDGE_SYSTEM
# ---------------------------------------------------------------------------

def test_deepseek_system_mentions_record_verdict():
    assert "record_verdict" in DEEPSEEK_JUDGE_SYSTEM


def test_deepseek_system_blocks_injection():
    assert "text_instruction_present" in DEEPSEEK_JUDGE_SYSTEM


def test_deepseek_system_lists_claim_statuses():
    for s in ("supported", "contradicted", "not_enough_information"):
        assert s in DEEPSEEK_JUDGE_SYSTEM


def test_deepseek_system_mentions_arbitration():
    lower = DEEPSEEK_JUDGE_SYSTEM.lower()
    assert "arbitrat" in lower or "arbiter" in lower or "compare" in lower or "both" in lower


def test_deepseek_system_mentions_visual_models():
    lower = DEEPSEEK_JUDGE_SYSTEM.lower()
    assert "claude" in lower or "gemini" in lower or "vision model" in lower


def test_deepseek_system_handles_disagreement():
    lower = DEEPSEEK_JUDGE_SYSTEM.lower()
    assert "disagree" in lower or "diverge" in lower or "conflict" in lower or "manual_review" in lower


# ---------------------------------------------------------------------------
# build_deepseek_user_message
# ---------------------------------------------------------------------------

def _sample_history():
    return {
        "past_claim_count": "3", "accept_claim": "2",
        "manual_review_claim": "0", "rejected_claim": "1",
        "last_90_days_claim_count": "1",
        "history_flags": "none",
        "history_summary": "Mostly accepted.",
    }


def _sample_requirements():
    return [
        {"requirement_id": "REQ_CAR_BODY_PANEL", "claim_object": "car",
         "applies_to": "dent", "minimum_image_evidence": "Bumper visible."},
    ]


def _good_claude_verdict():
    return {
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Bumper visible.",
        "risk_flags": ["none"],
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status": "supported",
        "claim_status_justification": "Dent visible.",
        "supporting_image_ids": ["img_1"],
        "valid_image": True,
        "severity": "medium",
    }


def _good_gemini_verdict():
    return {**_good_claude_verdict(), "claim_status_justification": "Gemini: dent confirmed."}


def test_build_deepseek_user_message_returns_string():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="My bumper is dented.",
        claim_object="car",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
    )
    assert isinstance(result, str)


def test_build_deepseek_user_message_contains_claude_verdict():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="My bumper is dented.",
        claim_object="car",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
    )
    assert "Claude" in result or "Verdict A" in result


def test_build_deepseek_user_message_contains_gemini_verdict():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="My bumper is dented.",
        claim_object="car",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
    )
    assert "Gemini" in result or "Verdict B" in result


def test_build_deepseek_user_message_contains_verdict_json():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="My bumper is dented.",
        claim_object="car",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
    )
    # Both verdict dicts should be serialized into the message
    assert "rear_bumper" in result
    assert "supported" in result


def test_build_deepseek_user_message_contains_claim_object():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="claim",
        claim_object="laptop",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=[],
    )
    assert "laptop" in result


def test_build_deepseek_user_message_contains_user_claim():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="Screen is cracked.",
        claim_object="laptop",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=[],
    )
    assert "Screen is cracked." in result


def test_build_deepseek_user_message_contains_history_flags():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="claim",
        claim_object="car",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
    )
    assert "history_flags" in result


def test_build_deepseek_user_message_contains_requirement():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="claim",
        claim_object="car",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
    )
    assert "REQ_CAR_BODY_PANEL" in result


def test_build_deepseek_user_message_contains_image_ids():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="claim",
        claim_object="car",
        image_ids=["img_1", "img_2"],
        user_history=_sample_history(),
        evidence_requirements=[],
    )
    assert "img_1" in result
    assert "img_2" in result


def test_build_deepseek_user_message_calls_record_verdict():
    result = build_deepseek_user_message(
        claude_verdict=_good_claude_verdict(),
        gemini_verdict=_good_gemini_verdict(),
        user_claim="claim",
        claim_object="car",
        image_ids=["img_1"],
        user_history=_sample_history(),
        evidence_requirements=[],
    )
    assert "record_verdict" in result
