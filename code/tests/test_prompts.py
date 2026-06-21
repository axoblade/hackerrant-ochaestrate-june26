"""Unit tests for prompts.py — system prompt content and user message builder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from prompts import SYSTEM_PROMPT, build_user_message


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

def test_system_prompt_mentions_tool():
    assert "record_verdict" in SYSTEM_PROMPT


def test_system_prompt_blocks_prompt_injection():
    assert "text_instruction_present" in SYSTEM_PROMPT
    assert "Ignore" in SYSTEM_PROMPT or "ignore" in SYSTEM_PROMPT


def test_system_prompt_lists_claim_statuses():
    for status in ("supported", "contradicted", "not_enough_information"):
        assert status in SYSTEM_PROMPT


def test_system_prompt_lists_severities():
    for sev in ("none", "low", "medium", "high", "unknown"):
        assert sev in SYSTEM_PROMPT


def test_system_prompt_mentions_multilingual():
    assert "multilingual" in SYSTEM_PROMPT.lower() or "Hindi" in SYSTEM_PROMPT or "Spanish" in SYSTEM_PROMPT


def test_system_prompt_mentions_user_history():
    assert "history" in SYSTEM_PROMPT.lower()


# ---------------------------------------------------------------------------
# build_user_message
# ---------------------------------------------------------------------------

def _sample_history():
    return {
        "past_claim_count": "3",
        "accept_claim": "2",
        "manual_review_claim": "1",
        "rejected_claim": "0",
        "last_90_days_claim_count": "1",
        "history_flags": "none",
        "history_summary": "Low-risk user.",
    }


def _sample_requirements():
    return [
        {
            "requirement_id": "REQ_CAR_BODY_PANEL",
            "claim_object": "car",
            "applies_to": "dent or scratch",
            "minimum_image_evidence": "The bumper should be visible.",
        }
    ]


def _sample_images():
    return [
        {"id": "img_1", "media_type": "image/jpeg", "data": "fakebase64data"},
    ]


def test_build_user_message_returns_list():
    content = build_user_message(
        user_claim="My bumper is dented.",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=_sample_images(),
    )
    assert isinstance(content, list)
    assert len(content) > 0


def test_build_user_message_first_block_is_text():
    content = build_user_message(
        user_claim="My bumper is dented.",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=_sample_images(),
    )
    assert content[0]["type"] == "text"


def test_build_user_message_contains_claim_object():
    content = build_user_message(
        user_claim="My bumper is dented.",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=_sample_images(),
    )
    text = content[0]["text"]
    assert "car" in text


def test_build_user_message_contains_user_claim():
    content = build_user_message(
        user_claim="My bumper is dented.",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=_sample_images(),
    )
    text = content[0]["text"]
    assert "My bumper is dented." in text


def test_build_user_message_contains_history_flags():
    content = build_user_message(
        user_claim="Claim text",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=_sample_images(),
    )
    text = content[0]["text"]
    assert "history_flags" in text


def test_build_user_message_contains_requirement_id():
    content = build_user_message(
        user_claim="Claim text",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=_sample_images(),
    )
    text = content[0]["text"]
    assert "REQ_CAR_BODY_PANEL" in text


def test_build_user_message_includes_image_blocks():
    images = [
        {"id": "img_1", "media_type": "image/jpeg", "data": "base64abc"},
        {"id": "img_2", "media_type": "image/jpeg", "data": "base64def"},
    ]
    content = build_user_message(
        user_claim="Claim",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=images,
    )
    image_blocks = [b for b in content if b.get("type") == "image"]
    assert len(image_blocks) == 2


def test_build_user_message_image_ids_labelled():
    images = [
        {"id": "img_1", "media_type": "image/jpeg", "data": "base64abc"},
    ]
    content = build_user_message(
        user_claim="Claim",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=images,
    )
    # There should be a text block containing "img_1" right before the image block
    text_before_image = [
        b for b in content
        if b.get("type") == "text" and "img_1" in b.get("text", "")
    ]
    assert len(text_before_image) >= 1


def test_build_user_message_no_images():
    content = build_user_message(
        user_claim="Claim",
        claim_object="car",
        user_history=_sample_history(),
        evidence_requirements=_sample_requirements(),
        image_b64_list=[],
    )
    image_blocks = [b for b in content if b.get("type") == "image"]
    assert len(image_blocks) == 0


def test_build_user_message_image_source_structure():
    images = [{"id": "img_1", "media_type": "image/jpeg", "data": "b64data"}]
    content = build_user_message(
        user_claim="Claim",
        claim_object="laptop",
        user_history=_sample_history(),
        evidence_requirements=[],
        image_b64_list=images,
    )
    image_blocks = [b for b in content if b.get("type") == "image"]
    assert image_blocks[0]["source"]["type"] == "base64"
    assert image_blocks[0]["source"]["data"] == "b64data"
    assert image_blocks[0]["source"]["media_type"] == "image/jpeg"
