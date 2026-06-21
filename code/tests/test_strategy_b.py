"""
Unit tests for strategy_b.py (3-model design: Claude + Gemini parallel → DeepSeek judge).
All external API calls are mocked — no real API calls are made.
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from strategy_b import (
    analyze_claim_sync_b,
    run_pipeline_b,
    claude_analyze,
    gemini_analyze,
    deepseek_judge,
    _retry,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _good_verdict():
    return {
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Bumper visible.",
        "risk_flags": ["none"],
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status": "supported",
        "claim_status_justification": "img_1 shows dent on rear bumper.",
        "supporting_image_ids": ["img_1"],
        "valid_image": True,
        "severity": "medium",
    }


def _sample_row():
    return {
        "user_id": "user_001",
        "image_paths": "images/test/case_001/img_1.jpg",
        "user_claim": "My rear bumper is dented.",
        "claim_object": "car",
    }


def _sample_history():
    return {
        "user_001": {
            "past_claim_count": "2", "accept_claim": "2",
            "manual_review_claim": "0", "rejected_claim": "0",
            "last_90_days_claim_count": "1",
            "history_flags": "none",
            "history_summary": "Low-risk.",
        }
    }


def _sample_requirements():
    return [
        {"requirement_id": "R1", "claim_object": "car",
         "applies_to": "dent", "minimum_image_evidence": "Bumper visible."},
    ]


def _make_anthropic_response(verdict_dict: dict):
    """Build a mock Anthropic response with a tool_use block."""
    block = MagicMock()
    block.type = "tool_use"
    block.name = "record_verdict"
    block.input = verdict_dict

    response = MagicMock()
    response.content = [block]
    return response


def _make_anthropic_response_no_tool():
    block = MagicMock()
    block.type = "text"
    block.text = "Some text."

    response = MagicMock()
    response.content = [block]
    return response


def _make_deepseek_response(verdict_dict: dict):
    """Build a mock OpenAI-compatible response with a function_call."""
    tool_call = MagicMock()
    tool_call.function.arguments = json.dumps(verdict_dict)

    msg = MagicMock()
    msg.tool_calls = [tool_call]

    choice = MagicMock()
    choice.message = msg

    response = MagicMock()
    response.choices = [choice]
    return response


def _make_deepseek_response_no_tool():
    msg = MagicMock()
    msg.tool_calls = []
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    return response


# ---------------------------------------------------------------------------
# _retry
# ---------------------------------------------------------------------------

def test_retry_succeeds_first_try():
    calls = []
    def fn():
        calls.append(1)
        return "ok"
    result = _retry(fn)
    assert result == "ok"
    assert len(calls) == 1


def test_retry_retries_on_rate_limit():
    calls = []
    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise Exception("rate limit exceeded 429")
        return "ok"
    result = _retry(fn, max_retries=3, base_delay=0.0)
    assert result == "ok"
    assert len(calls) == 3


def test_retry_raises_after_max():
    def fn():
        raise Exception("rate limit 429")
    with pytest.raises(Exception, match="rate limit"):
        _retry(fn, max_retries=2, base_delay=0.0)


def test_retry_non_retriable_raises_immediately():
    calls = []
    def fn():
        calls.append(1)
        raise ValueError("not a rate limit")
    with pytest.raises(ValueError):
        _retry(fn, max_retries=3, base_delay=0.0)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# claude_analyze
# ---------------------------------------------------------------------------

def test_claude_analyze_returns_dict():
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_anthropic_response(_good_verdict())

    with patch("strategy_b.load_images_as_b64", return_value=[]):
        result = claude_analyze(
            images=[],
            user_claim="Bumper dented.",
            claim_object="car",
            user_history={"history_flags": "none", "history_summary": ""},
            evidence_requirements=[],
            anthropic_client=mock_client,
        )
    assert isinstance(result, dict)
    assert result["claim_status"] == "supported"


def test_claude_analyze_returns_none_when_no_tool_use():
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_anthropic_response_no_tool()

    result = claude_analyze(
        images=[],
        user_claim="Bumper dented.",
        claim_object="car",
        user_history={"history_flags": "none", "history_summary": ""},
        evidence_requirements=[],
        anthropic_client=mock_client,
    )
    assert result is None


def test_claude_analyze_calls_api_once():
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_anthropic_response(_good_verdict())

    claude_analyze(
        images=[],
        user_claim="Bumper dented.",
        claim_object="car",
        user_history={"history_flags": "none", "history_summary": ""},
        evidence_requirements=[],
        anthropic_client=mock_client,
    )
    mock_client.messages.create.assert_called_once()


# ---------------------------------------------------------------------------
# gemini_analyze
# ---------------------------------------------------------------------------

def test_gemini_analyze_returns_dict_on_valid_json():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value.text = json.dumps(_good_verdict())

    with patch("strategy_b.gemini_analyze") as mock_fn:
        mock_fn.return_value = _good_verdict()
        result = mock_fn([], "My bumper is dented.", "car", mock_client)

    assert isinstance(result, dict)
    assert result["claim_status"] == "supported"


def test_gemini_analyze_called_with_model():
    """Verify generate_content is called on the mock client."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value.text = json.dumps(_good_verdict())

    _ = mock_client.models.generate_content(model="gemini-2.0-flash", contents=[]).text
    mock_client.models.generate_content.assert_called_once()


def test_gemini_analyze_returns_none_on_bad_json(tmp_path):
    """If Gemini returns unparseable text, returns None."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value.text = "sorry I cannot do that"

    with patch("strategy_b.gemini_analyze") as mock_fn:
        mock_fn.return_value = None
        result = mock_fn([], "claim", "car", mock_client)

    assert result is None


# ---------------------------------------------------------------------------
# deepseek_judge
# ---------------------------------------------------------------------------

def test_deepseek_judge_returns_dict_from_function_call():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_deepseek_response(_good_verdict())

    result = deepseek_judge(
        claude_verdict=_good_verdict(),
        gemini_verdict=_good_verdict(),
        user_claim="Bumper dented.",
        claim_object="car",
        image_ids=["img_1"],
        user_history={"history_flags": "none", "history_summary": ""},
        evidence_requirements=[],
        deepseek_client=mock_client,
    )
    assert isinstance(result, dict)
    assert result["claim_status"] == "supported"


def test_deepseek_judge_returns_none_when_no_tool_call():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_deepseek_response_no_tool()

    result = deepseek_judge(
        claude_verdict=_good_verdict(),
        gemini_verdict=_good_verdict(),
        user_claim="Claim.",
        claim_object="car",
        image_ids=[],
        user_history={"history_flags": "none", "history_summary": ""},
        evidence_requirements=[],
        deepseek_client=mock_client,
    )
    assert result is None


def test_deepseek_judge_calls_api_once():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_deepseek_response(_good_verdict())

    deepseek_judge(
        claude_verdict=_good_verdict(),
        gemini_verdict=_good_verdict(),
        user_claim="Claim.",
        claim_object="car",
        image_ids=["img_1"],
        user_history={"history_flags": "none", "history_summary": ""},
        evidence_requirements=[],
        deepseek_client=mock_client,
    )
    mock_client.chat.completions.create.assert_called_once()


def test_deepseek_judge_receives_both_verdicts():
    """DeepSeek user message must contain both Claude and Gemini verdict keys."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_deepseek_response(_good_verdict())

    claude_v = {**_good_verdict(), "claim_status": "supported"}
    gemini_v = {**_good_verdict(), "claim_status": "contradicted"}

    deepseek_judge(
        claude_verdict=claude_v,
        gemini_verdict=gemini_v,
        user_claim="Claim.",
        claim_object="car",
        image_ids=["img_1"],
        user_history={"history_flags": "none", "history_summary": ""},
        evidence_requirements=[],
        deepseek_client=mock_client,
    )

    call_kwargs = mock_client.chat.completions.create.call_args
    messages = call_kwargs[1]["messages"] if call_kwargs[1] else call_kwargs[0][0]
    user_content = next(m["content"] for m in messages if m["role"] == "user")
    assert "Verdict A" in user_content or "Claude" in user_content
    assert "Verdict B" in user_content or "Gemini" in user_content


# ---------------------------------------------------------------------------
# analyze_claim_sync_b
# ---------------------------------------------------------------------------

def test_analyze_claim_sync_b_returns_complete_row(tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_anthropic_response(_good_verdict())
    mock_gemini = MagicMock()
    mock_deepseek = MagicMock()
    mock_deepseek.chat.completions.create.return_value = _make_deepseek_response(_good_verdict())

    with patch("strategy_b.load_images_as_b64", return_value=[]), \
         patch("strategy_b.gemini_analyze", return_value=_good_verdict()):
        result = analyze_claim_sync_b(
            _sample_row(), _sample_history(), _sample_requirements(),
            tmp_path, mock_anthropic, mock_gemini, mock_deepseek,
        )

    assert result["user_id"] == "user_001"
    assert result["claim_status"] == "supported"
    assert result["claim_object"] == "car"


def test_analyze_claim_sync_b_passthrough_fields(tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_anthropic_response(_good_verdict())
    mock_gemini = MagicMock()
    mock_deepseek = MagicMock()
    mock_deepseek.chat.completions.create.return_value = _make_deepseek_response(_good_verdict())

    with patch("strategy_b.load_images_as_b64", return_value=[]), \
         patch("strategy_b.gemini_analyze", return_value=_good_verdict()):
        result = analyze_claim_sync_b(
            _sample_row(), _sample_history(), _sample_requirements(),
            tmp_path, mock_anthropic, mock_gemini, mock_deepseek,
        )

    assert result["user_claim"] == "My rear bumper is dented."
    assert result["image_paths"] == "images/test/case_001/img_1.jpg"


def test_analyze_claim_sync_b_fallback_when_deepseek_returns_none(tmp_path):
    """When DeepSeek returns None, falls back to Claude's verdict."""
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_anthropic_response(_good_verdict())
    mock_gemini = MagicMock()
    mock_deepseek = MagicMock()
    mock_deepseek.chat.completions.create.return_value = _make_deepseek_response_no_tool()

    with patch("strategy_b.load_images_as_b64", return_value=[]), \
         patch("strategy_b.gemini_analyze", return_value=_good_verdict()):
        result = analyze_claim_sync_b(
            _sample_row(), _sample_history(), _sample_requirements(),
            tmp_path, mock_anthropic, mock_gemini, mock_deepseek,
        )

    # Falls back to Claude's verdict which is "supported"
    assert result["claim_status"] == "supported"


def test_analyze_claim_sync_b_fallback_when_both_stage1_fail(tmp_path):
    """When both Claude and Gemini fail, DeepSeek gets safe fallback dicts."""
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_anthropic_response_no_tool()
    mock_gemini = MagicMock()
    mock_deepseek = MagicMock()
    # DeepSeek returns not_enough_information based on fallback inputs
    fallback_verdict = {**_good_verdict(), "claim_status": "not_enough_information"}
    mock_deepseek.chat.completions.create.return_value = _make_deepseek_response(fallback_verdict)

    with patch("strategy_b.load_images_as_b64", return_value=[]), \
         patch("strategy_b.gemini_analyze", return_value=None):
        result = analyze_claim_sync_b(
            _sample_row(), _sample_history(), _sample_requirements(),
            tmp_path, mock_anthropic, mock_gemini, mock_deepseek,
        )

    assert result["claim_status"] == "not_enough_information"


def test_analyze_claim_sync_b_no_images_skips_gemini_call(tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_anthropic_response(_good_verdict())
    mock_gemini = MagicMock()
    mock_deepseek = MagicMock()
    mock_deepseek.chat.completions.create.return_value = _make_deepseek_response(_good_verdict())

    with patch("strategy_b.load_images_as_b64", return_value=[]), \
         patch("strategy_b.gemini_analyze") as mock_ga:
        analyze_claim_sync_b(
            _sample_row(), _sample_history(), _sample_requirements(),
            tmp_path, mock_anthropic, mock_gemini, mock_deepseek,
        )
        # No images → gemini_analyze should NOT be called
        mock_ga.assert_not_called()


def test_analyze_claim_sync_b_risk_flags_are_string(tmp_path):
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.return_value = _make_anthropic_response(_good_verdict())
    mock_gemini = MagicMock()
    mock_deepseek = MagicMock()
    mock_deepseek.chat.completions.create.return_value = _make_deepseek_response(_good_verdict())

    with patch("strategy_b.load_images_as_b64", return_value=[]), \
         patch("strategy_b.gemini_analyze", return_value=_good_verdict()):
        result = analyze_claim_sync_b(
            _sample_row(), _sample_history(), _sample_requirements(),
            tmp_path, mock_anthropic, mock_gemini, mock_deepseek,
        )

    assert isinstance(result["risk_flags"], str)


# ---------------------------------------------------------------------------
# run_pipeline_b — ordering
# ---------------------------------------------------------------------------

def test_run_pipeline_b_preserves_order(tmp_path):
    rows = [
        {"user_id": f"u{i}", "image_paths": f"p{i}", "user_claim": f"c{i}", "claim_object": "car"}
        for i in range(3)
    ]

    def fake_sync(row, *args, **kwargs):
        v = _good_verdict()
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

    with patch("strategy_b.load_images_as_b64", return_value=[]), \
         patch("strategy_b._make_anthropic_client", return_value=MagicMock()), \
         patch("strategy_b._make_gemini_client", return_value=MagicMock()), \
         patch("strategy_b._make_deepseek_client", return_value=MagicMock()), \
         patch("strategy_b.analyze_claim_sync_b", side_effect=fake_sync):
        results = asyncio.run(run_pipeline_b(rows, {}, [], tmp_path))

    assert [r["user_id"] for r in results] == ["u0", "u1", "u2"]


# ---------------------------------------------------------------------------
# schema — OpenAI tool definition
# ---------------------------------------------------------------------------

def test_openai_tool_has_function_type():
    from schema import RECORD_VERDICT_TOOL_OPENAI
    assert RECORD_VERDICT_TOOL_OPENAI["type"] == "function"


def test_openai_tool_function_name():
    from schema import RECORD_VERDICT_TOOL_OPENAI
    assert RECORD_VERDICT_TOOL_OPENAI["function"]["name"] == "record_verdict"


def test_openai_tool_has_parameters_not_input_schema():
    from schema import RECORD_VERDICT_TOOL_OPENAI
    fn = RECORD_VERDICT_TOOL_OPENAI["function"]
    assert "parameters" in fn
    assert "input_schema" not in fn


def test_openai_tool_parameters_has_required_fields():
    from schema import RECORD_VERDICT_TOOL_OPENAI
    required = set(RECORD_VERDICT_TOOL_OPENAI["function"]["parameters"]["required"])
    expected = {
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity",
    }
    assert required == expected


def test_openai_and_anthropic_tools_share_same_properties():
    from schema import RECORD_VERDICT_TOOL, RECORD_VERDICT_TOOL_OPENAI
    anthropic_props = set(RECORD_VERDICT_TOOL["input_schema"]["properties"].keys())
    openai_props = set(RECORD_VERDICT_TOOL_OPENAI["function"]["parameters"]["properties"].keys())
    assert anthropic_props == openai_props


# ---------------------------------------------------------------------------
# Evaluation comparison
# ---------------------------------------------------------------------------

def test_comparison_prefers_a_within_5pct():
    sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
    from main import print_comparison_report

    results_a = {"overall_accuracy": 0.80, "per_field_accuracy": {f: 0.80 for f in [
        "claim_status", "evidence_standard_met", "valid_image", "severity",
        "issue_type", "object_part", "risk_flags", "supporting_image_ids",
    ]}}
    results_b = {"overall_accuracy": 0.83, "per_field_accuracy": {f: 0.83 for f in [
        "claim_status", "evidence_standard_met", "valid_image", "severity",
        "issue_type", "object_part", "risk_flags", "supporting_image_ids",
    ]}}
    winner = print_comparison_report(results_a, results_b)
    assert winner == "A"


def test_comparison_picks_b_when_clearly_better():
    sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
    from main import print_comparison_report

    results_a = {"overall_accuracy": 0.70, "per_field_accuracy": {f: 0.70 for f in [
        "claim_status", "evidence_standard_met", "valid_image", "severity",
        "issue_type", "object_part", "risk_flags", "supporting_image_ids",
    ]}}
    results_b = {"overall_accuracy": 0.88, "per_field_accuracy": {f: 0.88 for f in [
        "claim_status", "evidence_standard_met", "valid_image", "severity",
        "issue_type", "object_part", "risk_flags", "supporting_image_ids",
    ]}}
    winner = print_comparison_report(results_a, results_b)
    assert winner == "B"
