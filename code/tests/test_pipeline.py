"""
Unit tests for pipeline.py — uses a mock Anthropic client to avoid real API calls.
Tests validate message construction, tool-use extraction, fallback logic, and ordering.
"""

import sys
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from pipeline import analyze_claim_sync, run_pipeline


# ---------------------------------------------------------------------------
# Helpers — mock Claude response builders
# ---------------------------------------------------------------------------

def _make_tool_use_block(verdict_input: dict):
    block = MagicMock()
    block.type = "tool_use"
    block.name = "record_verdict"
    block.input = verdict_input
    return block


def _make_text_block(text: str = ""):
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _make_response(blocks):
    response = MagicMock()
    response.content = blocks
    return response


def _good_verdict():
    return {
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Bumper visible.",
        "risk_flags": ["none"],
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status": "supported",
        "claim_status_justification": "img_1 shows dent.",
        "supporting_image_ids": ["img_1"],
        "valid_image": True,
        "severity": "medium",
    }


def _sample_row():
    return {
        "user_id": "user_001",
        "image_paths": "images/test/case_001/img_1.jpg",
        "user_claim": "My bumper is dented.",
        "claim_object": "car",
    }


def _sample_user_history():
    return {
        "user_001": {
            "past_claim_count": "2", "accept_claim": "2",
            "manual_review_claim": "0", "rejected_claim": "0",
            "last_90_days_claim_count": "1", "history_flags": "none",
            "history_summary": "Low-risk.",
        }
    }


def _sample_requirements():
    return [
        {"requirement_id": "REQ_CAR_BODY_PANEL", "claim_object": "car",
         "applies_to": "dent or scratch", "minimum_image_evidence": "Bumper visible."},
        {"requirement_id": "REQ_GENERAL_OBJECT_PART", "claim_object": "all",
         "applies_to": "general", "minimum_image_evidence": "Object visible."},
    ]


# ---------------------------------------------------------------------------
# analyze_claim_sync — happy path
# ---------------------------------------------------------------------------

def test_analyze_claim_sync_returns_complete_row(tmp_path):
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_response(
        [_make_tool_use_block(_good_verdict())]
    )

    with patch("pipeline.load_images_as_b64", return_value=[]):
        result = analyze_claim_sync(
            _sample_row(), _sample_user_history(), _sample_requirements(),
            tmp_path, mock_client,
        )

    assert result["user_id"] == "user_001"
    assert result["claim_status"] == "supported"
    assert result["image_paths"] == "images/test/case_001/img_1.jpg"
    assert result["claim_object"] == "car"


def test_analyze_claim_sync_passthrough_fields_preserved(tmp_path):
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_response(
        [_make_tool_use_block(_good_verdict())]
    )

    with patch("pipeline.load_images_as_b64", return_value=[]):
        result = analyze_claim_sync(
            _sample_row(), _sample_user_history(), _sample_requirements(),
            tmp_path, mock_client,
        )

    assert result["user_claim"] == "My bumper is dented."


def test_analyze_claim_sync_risk_flags_as_string(tmp_path):
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_response(
        [_make_tool_use_block(_good_verdict())]
    )

    with patch("pipeline.load_images_as_b64", return_value=[]):
        result = analyze_claim_sync(
            _sample_row(), _sample_user_history(), _sample_requirements(),
            tmp_path, mock_client,
        )

    assert isinstance(result["risk_flags"], str)


# ---------------------------------------------------------------------------
# analyze_claim_sync — no tool_use block fallback
# ---------------------------------------------------------------------------

def test_analyze_claim_sync_fallback_when_no_tool_use(tmp_path):
    mock_client = MagicMock()
    # Return only a text block, no tool_use
    mock_client.messages.create.return_value = _make_response(
        [_make_text_block("I cannot assess this.")]
    )

    with patch("pipeline.load_images_as_b64", return_value=[]):
        result = analyze_claim_sync(
            _sample_row(), _sample_user_history(), _sample_requirements(),
            tmp_path, mock_client,
        )

    assert result["claim_status"] == "not_enough_information"
    assert result["valid_image"] is False
    assert "manual_review_required" in result["risk_flags"]


# ---------------------------------------------------------------------------
# analyze_claim_sync — unknown user fallback history
# ---------------------------------------------------------------------------

def test_analyze_claim_sync_unknown_user_uses_fallback(tmp_path):
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_response(
        [_make_tool_use_block(_good_verdict())]
    )

    row = _sample_row()
    row["user_id"] = "user_999"  # not in history

    with patch("pipeline.load_images_as_b64", return_value=[]):
        result = analyze_claim_sync(
            row, _sample_user_history(), _sample_requirements(),
            tmp_path, mock_client,
        )

    # Should complete without error
    assert result["user_id"] == "user_999"


# ---------------------------------------------------------------------------
# analyze_claim_sync — API is called once per claim
# ---------------------------------------------------------------------------

def test_analyze_claim_sync_calls_api_once(tmp_path):
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_response(
        [_make_tool_use_block(_good_verdict())]
    )

    with patch("pipeline.load_images_as_b64", return_value=[]):
        analyze_claim_sync(
            _sample_row(), _sample_user_history(), _sample_requirements(),
            tmp_path, mock_client,
        )

    mock_client.messages.create.assert_called_once()


# ---------------------------------------------------------------------------
# run_pipeline — ordering guarantee
# ---------------------------------------------------------------------------

def test_run_pipeline_preserves_order(tmp_path):
    rows = [
        {"user_id": "user_001", "image_paths": "p1", "user_claim": "c1", "claim_object": "car"},
        {"user_id": "user_002", "image_paths": "p2", "user_claim": "c2", "claim_object": "laptop"},
        {"user_id": "user_003", "image_paths": "p3", "user_claim": "c3", "claim_object": "package"},
    ]

    def fake_analyze_sync(row, *args, **kwargs):
        v = _good_verdict()
        v["claim_status"] = "supported"
        return {
            "user_id": row["user_id"],
            "image_paths": row["image_paths"],
            "user_claim": row["user_claim"],
            "claim_object": row["claim_object"],
            **{k: v[k] for k in v},
            "risk_flags": "none",
            "supporting_image_ids": "img_1",
            "evidence_standard_met": True,
            "valid_image": True,
        }

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=MagicMock()), \
         patch("pipeline.analyze_claim_sync", side_effect=fake_analyze_sync):

        results = asyncio.run(run_pipeline(rows, {}, [], tmp_path))

    assert [r["user_id"] for r in results] == ["user_001", "user_002", "user_003"]


# ---------------------------------------------------------------------------
# evaluate (evaluation module smoke test)
# ---------------------------------------------------------------------------

def test_evaluate_perfect_match():
    sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
    from main import evaluate

    gt = [{
        "user_id": "user_001",
        "image_paths": "images/sample/case_001/img_1.jpg",
        "claim_status": "supported",
        "evidence_standard_met": "true",
        "valid_image": "true",
        "severity": "medium",
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "risk_flags": "none",
        "supporting_image_ids": "img_1",
    }]

    preds = [{
        "user_id": "user_001",
        "image_paths": "images/sample/case_001/img_1.jpg",
        "claim_status": "supported",
        "evidence_standard_met": "true",
        "valid_image": "true",
        "severity": "medium",
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "risk_flags": "none",
        "supporting_image_ids": "img_1",
    }]

    result = evaluate(gt, preds)
    assert result["overall_accuracy"] == 1.0


def test_evaluate_all_wrong():
    sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
    from main import evaluate

    gt = [{
        "user_id": "user_001",
        "image_paths": "p",
        "claim_status": "supported",
        "evidence_standard_met": "true",
        "valid_image": "true",
        "severity": "medium",
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "risk_flags": "none",
        "supporting_image_ids": "img_1",
    }]
    preds = [{
        "user_id": "user_001",
        "image_paths": "p",
        "claim_status": "contradicted",
        "evidence_standard_met": "false",
        "valid_image": "false",
        "severity": "high",
        "issue_type": "crack",
        "object_part": "door",
        "risk_flags": "blurry_image",
        "supporting_image_ids": "none",
    }]

    result = evaluate(gt, preds)
    assert result["overall_accuracy"] == 0.0


def test_evaluate_set_field_order_insensitive():
    sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
    from main import evaluate

    gt = [{
        "user_id": "u1", "image_paths": "p",
        "claim_status": "supported", "evidence_standard_met": "true",
        "valid_image": "true", "severity": "medium", "issue_type": "dent",
        "object_part": "door", "risk_flags": "blurry_image;user_history_risk",
        "supporting_image_ids": "img_2;img_1",
    }]
    preds = [{
        "user_id": "u1", "image_paths": "p",
        "claim_status": "supported", "evidence_standard_met": "true",
        "valid_image": "true", "severity": "medium", "issue_type": "dent",
        "object_part": "door", "risk_flags": "user_history_risk;blurry_image",  # different order
        "supporting_image_ids": "img_1;img_2",  # different order
    }]

    result = evaluate(gt, preds)
    assert result["overall_accuracy"] == 1.0
