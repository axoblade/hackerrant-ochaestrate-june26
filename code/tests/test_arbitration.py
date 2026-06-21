"""
Unit tests for arbitration.py — per-claim A vs B merge logic.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from arbitration import arbitrate_results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row(user_id: str, claim_status: str, **overrides) -> dict:
    base = {
        "user_id": user_id,
        "image_paths": f"images/test/case_001/img_1.jpg",
        "user_claim": "My bumper is dented.",
        "claim_object": "car",
        "claim_status": claim_status,
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Image shows damage.",
        "risk_flags": "none",
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status_justification": "Visible dent.",
        "supporting_image_ids": "img_1",
        "valid_image": True,
        "severity": "medium",
    }
    base.update(overrides)
    return base


def _mock_deepseek_verdict(claim_status: str) -> dict:
    return {
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "DeepSeek decided.",
        "risk_flags": ["none"],
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status": claim_status,
        "claim_status_justification": "DeepSeek arbitrated.",
        "supporting_image_ids": ["img_1"],
        "valid_image": True,
        "severity": "medium",
    }


# ---------------------------------------------------------------------------
# Agreement cases — no DeepSeek call
# ---------------------------------------------------------------------------

def test_all_agree_no_deepseek_call():
    """When all claims agree, DeepSeek must not be called."""
    results_a = [_row("u1", "supported"), _row("u2", "contradicted")]
    results_b = [_row("u1", "supported"), _row("u2", "contradicted")]

    with patch("strategy_b._make_deepseek_client") as mock_client:
        out = arbitrate_results(results_a, results_b, {}, [])

    mock_client.assert_not_called()
    assert len(out) == 2
    assert out[0]["claim_status"] == "supported"
    assert out[1]["claim_status"] == "contradicted"


def test_agree_uses_strategy_a_result():
    """On agreement the result must be Strategy A's dict (not B's)."""
    a = _row("u1", "supported", claim_status_justification="from A")
    b = _row("u1", "supported", claim_status_justification="from B")

    with patch("strategy_b._make_deepseek_client"):
        out = arbitrate_results([a], [b], {}, [])

    assert out[0]["claim_status_justification"] == "from A"


def test_agree_preserves_order():
    """Output order must match input order even with all agreements."""
    results_a = [_row(f"u{i}", "supported") for i in range(5)]
    results_b = [_row(f"u{i}", "supported") for i in range(5)]

    with patch("strategy_b._make_deepseek_client"):
        out = arbitrate_results(results_a, results_b, {}, [])

    assert [r["user_id"] for r in out] == [f"u{i}" for i in range(5)]


# ---------------------------------------------------------------------------
# Disagreement cases — DeepSeek called
# ---------------------------------------------------------------------------

def test_dispute_calls_deepseek():
    """On a claim_status mismatch, deepseek_judge must be called once."""
    results_a = [_row("u1", "supported")]
    results_b = [_row("u1", "contradicted")]

    mock_verdict = _mock_deepseek_verdict("supported")
    with patch("strategy_b._make_deepseek_client"), \
         patch("strategy_b.deepseek_judge", return_value=mock_verdict) as mock_judge:
        arbitrate_results(results_a, results_b, {}, [])

    mock_judge.assert_called_once()


def test_dispute_deepseek_client_created_lazily():
    """DeepSeek client must only be created when the first dispute appears."""
    results_a = [_row("u1", "supported"), _row("u2", "supported")]
    results_b = [_row("u1", "supported"), _row("u2", "contradicted")]

    mock_verdict = _mock_deepseek_verdict("supported")
    with patch("strategy_b._make_deepseek_client") as mock_make, \
         patch("strategy_b.deepseek_judge", return_value=mock_verdict):
        arbitrate_results(results_a, results_b, {}, [])

    # Client created exactly once for the one disputed claim
    mock_make.assert_called_once()


def test_dispute_result_uses_deepseek_verdict():
    """The arbitrated result must carry DeepSeek's claim_status."""
    results_a = [_row("u1", "supported")]
    results_b = [_row("u1", "not_enough_information")]

    mock_verdict = _mock_deepseek_verdict("not_enough_information")
    with patch("strategy_b._make_deepseek_client"), \
         patch("strategy_b.deepseek_judge", return_value=mock_verdict):
        out = arbitrate_results(results_a, results_b, {}, [])

    assert out[0]["claim_status"] == "not_enough_information"


def test_dispute_image_ids_derived_without_loading_bytes():
    """Image IDs must be derived from the path string (no load_images_as_b64 call)."""
    results_a = [_row("u1", "supported", image_paths="images/test/case_001/img_1.jpg;images/test/case_001/img_2.jpg")]
    results_b = [_row("u1", "contradicted", image_paths="images/test/case_001/img_1.jpg;images/test/case_001/img_2.jpg")]

    mock_verdict = _mock_deepseek_verdict("supported")
    with patch("strategy_b._make_deepseek_client"), \
         patch("strategy_b.deepseek_judge", return_value=mock_verdict) as mock_judge, \
         patch("utils.load_images_as_b64") as mock_load:
        arbitrate_results(results_a, results_b, {}, [])

    mock_load.assert_not_called()
    # image_ids kwarg must be the stems of the paths
    _, kwargs = mock_judge.call_args
    assert kwargs["image_ids"] == ["img_1", "img_2"]


# ---------------------------------------------------------------------------
# Fallback cases
# ---------------------------------------------------------------------------

def test_dispute_deepseek_returns_none_falls_back_to_a():
    """If DeepSeek returns None, the result must be Strategy A's row."""
    a = _row("u1", "supported", claim_status_justification="from A")
    b = _row("u1", "contradicted")

    with patch("strategy_b._make_deepseek_client"), \
         patch("strategy_b.deepseek_judge", return_value=None):
        out = arbitrate_results([a], [b], {}, [])

    assert out[0]["claim_status_justification"] == "from A"


def test_dispute_deepseek_raises_falls_back_to_a():
    """If DeepSeek raises an exception, the result must be Strategy A's row."""
    a = _row("u1", "supported", claim_status_justification="from A")
    b = _row("u1", "not_enough_information")

    with patch("strategy_b._make_deepseek_client"), \
         patch("strategy_b.deepseek_judge", side_effect=RuntimeError("network error")):
        out = arbitrate_results([a], [b], {}, [])

    assert out[0]["claim_status_justification"] == "from A"


def test_dispute_invalid_verdict_falls_back_to_a():
    """If DeepSeek returns a verdict that fails validation, fall back to A."""
    a = _row("u1", "supported", claim_status_justification="from A")
    b = _row("u1", "contradicted")

    bad_verdict = {"claim_status": "totally_invalid_status"}
    with patch("strategy_b._make_deepseek_client"), \
         patch("strategy_b.deepseek_judge", return_value=bad_verdict):
        out = arbitrate_results([a], [b], {}, [])

    assert out[0]["claim_status_justification"] == "from A"


# ---------------------------------------------------------------------------
# Mixed agree / disagree
# ---------------------------------------------------------------------------

def test_mixed_preserves_order():
    """Output order must be preserved when some claims agree and some dispute."""
    results_a = [
        _row("u0", "supported"),
        _row("u1", "supported"),
        _row("u2", "contradicted"),
        _row("u3", "not_enough_information"),
    ]
    results_b = [
        _row("u0", "supported"),          # agree
        _row("u1", "contradicted"),        # dispute → DeepSeek says "supported"
        _row("u2", "contradicted"),        # agree
        _row("u3", "not_enough_information"),  # agree
    ]

    mock_verdict = _mock_deepseek_verdict("supported")
    with patch("strategy_b._make_deepseek_client"), \
         patch("strategy_b.deepseek_judge", return_value=mock_verdict):
        out = arbitrate_results(results_a, results_b, {}, [])

    assert len(out) == 4
    assert out[0]["user_id"] == "u0"
    assert out[1]["user_id"] == "u1"
    assert out[1]["claim_status"] == "supported"
    assert out[2]["user_id"] == "u2"
    assert out[3]["user_id"] == "u3"


def test_deepseek_client_created_once_for_multiple_disputes():
    """DeepSeek client must be created exactly once even with multiple disputes."""
    results_a = [_row(f"u{i}", "supported") for i in range(4)]
    results_b = [_row(f"u{i}", "contradicted") for i in range(4)]

    mock_verdict = _mock_deepseek_verdict("supported")
    with patch("strategy_b._make_deepseek_client") as mock_make, \
         patch("strategy_b.deepseek_judge", return_value=mock_verdict):
        arbitrate_results(results_a, results_b, {}, [])

    mock_make.assert_called_once()


def test_empty_inputs_return_empty():
    """Empty input lists must return an empty list without errors."""
    with patch("strategy_b._make_deepseek_client"):
        out = arbitrate_results([], [], {}, [])
    assert out == []
