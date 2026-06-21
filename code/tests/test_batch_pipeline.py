"""
Unit tests for the batch pipeline and prompt-caching additions to pipeline.py.

All tests mock the Anthropic client and batch API — no real network calls.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from pipeline import (
    analyze_claim_sync,
    run_pipeline_batch,
    _safe_fallback_raw,
    _get_system_cached,
    _get_tools_cached,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tool_use_block(verdict_input: dict):
    block = MagicMock()
    block.type = "tool_use"
    block.name = "record_verdict"
    block.input = verdict_input
    return block


def _good_verdict() -> dict:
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


def _sample_row(user_id: str = "user_001") -> dict:
    return {
        "user_id": user_id,
        "image_paths": "images/test/case_001/img_1.jpg",
        "user_claim": "My bumper is dented.",
        "claim_object": "car",
    }


def _make_batch_result(custom_id: str, verdict_input: dict):
    """Mock a succeeded batch result."""
    message = MagicMock()
    message.content = [_make_tool_use_block(verdict_input)]
    result = MagicMock()
    result.custom_id = custom_id
    result.result.type = "succeeded"
    result.result.message = message
    return result


def _make_batch_error_result(custom_id: str, error_msg: str = "server_error"):
    """Mock an errored batch result."""
    result = MagicMock()
    result.custom_id = custom_id
    result.result.type = "errored"
    result.result.error = error_msg
    return result


def _make_mock_client_with_batch(batch_results):
    """Build a mock Anthropic client whose batch API returns the given results."""
    mock_client = MagicMock()
    mock_batch = MagicMock()
    mock_batch.id = "msgbatch_test_001"
    mock_batch.processing_status = "ended"
    mock_batch.request_counts.processing = 0
    mock_batch.request_counts.succeeded = len(batch_results)
    mock_batch.request_counts.errored = 0
    mock_client.messages.batches.create.return_value = mock_batch
    mock_client.messages.batches.retrieve.return_value = mock_batch
    mock_client.messages.batches.results.return_value = iter(batch_results)
    return mock_client


# ---------------------------------------------------------------------------
# Prompt caching — system and tools
# ---------------------------------------------------------------------------

def test_system_cached_is_list():
    """System prompt must be a list (not a string) for cache_control to apply."""
    system = _get_system_cached()
    assert isinstance(system, list)
    assert len(system) == 1


def test_system_cached_has_cache_control():
    system = _get_system_cached()
    assert system[0].get("cache_control") == {"type": "ephemeral"}


def test_system_cached_has_type_text():
    system = _get_system_cached()
    assert system[0].get("type") == "text"


def test_system_cached_text_is_non_empty():
    system = _get_system_cached()
    assert isinstance(system[0].get("text"), str)
    assert len(system[0]["text"]) > 0


def test_tools_cached_is_list():
    tools = _get_tools_cached()
    assert isinstance(tools, list)
    assert len(tools) == 1


def test_tools_cached_has_cache_control():
    tools = _get_tools_cached()
    assert tools[0].get("cache_control") == {"type": "ephemeral"}


def test_tools_cached_has_name_record_verdict():
    tools = _get_tools_cached()
    assert tools[0].get("name") == "record_verdict"


def test_analyze_claim_sync_passes_cached_system_to_api(tmp_path):
    """analyze_claim_sync must pass the list-form system (not string) to the API."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [_make_tool_use_block(_good_verdict())]
    mock_client.messages.create.return_value = mock_response

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim"):
        analyze_claim_sync(_sample_row(), {}, [], tmp_path, mock_client)

    _, kwargs = mock_client.messages.create.call_args
    assert isinstance(kwargs["system"], list), "system must be a list for prompt caching"
    assert kwargs["system"][0].get("cache_control") == {"type": "ephemeral"}


def test_analyze_claim_sync_passes_cached_tool_to_api(tmp_path):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [_make_tool_use_block(_good_verdict())]
    mock_client.messages.create.return_value = mock_response

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim"):
        analyze_claim_sync(_sample_row(), {}, [], tmp_path, mock_client)

    _, kwargs = mock_client.messages.create.call_args
    tools = kwargs.get("tools", [])
    assert len(tools) == 1
    assert tools[0].get("cache_control") == {"type": "ephemeral"}


# ---------------------------------------------------------------------------
# _safe_fallback_raw
# ---------------------------------------------------------------------------

def test_safe_fallback_raw_has_required_keys():
    fb = _safe_fallback_raw()
    for key in ("claim_status", "evidence_standard_met", "valid_image", "severity"):
        assert key in fb


def test_safe_fallback_raw_claim_status_is_not_enough_information():
    assert _safe_fallback_raw()["claim_status"] == "not_enough_information"


# ---------------------------------------------------------------------------
# run_pipeline_batch — happy path
# ---------------------------------------------------------------------------

def test_run_pipeline_batch_returns_results_in_submission_order(tmp_path):
    """Results must be in the same order as the input claims, even if batch replies out of order."""
    claims = [_sample_row(f"user_00{i}") for i in range(3)]
    verdict = _good_verdict()
    # Batch replies in reverse order
    batch_results = [
        _make_batch_result("claim-2", {**verdict, "claim_status": "contradicted"}),
        _make_batch_result("claim-0", {**verdict, "claim_status": "supported"}),
        _make_batch_result("claim-1", {**verdict, "claim_status": "not_enough_information"}),
    ]
    mock_client = _make_mock_client_with_batch(batch_results)

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim"):
        results = run_pipeline_batch(claims, {}, [], tmp_path)

    assert len(results) == 3
    assert results[0]["user_id"] == "user_000"
    assert results[0]["claim_status"] == "supported"
    assert results[1]["claim_status"] == "not_enough_information"
    assert results[2]["claim_status"] == "contradicted"


def test_run_pipeline_batch_skips_cached_claims(tmp_path):
    """Claims already in the result cache must not be included in the batch request."""
    claims = [_sample_row("user_001"), _sample_row("user_002")]
    cached_result = {**_sample_row("user_001"), **_good_verdict(),
                     "risk_flags": "none", "supporting_image_ids": "img_1"}
    # user_001 is cached; user_002 is not
    def _get_cache(strategy, row):
        return cached_result if row["user_id"] == "user_001" else None

    verdict = _good_verdict()
    batch_results = [_make_batch_result("claim-1", verdict)]
    mock_client = _make_mock_client_with_batch(batch_results)

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", side_effect=_get_cache), \
         patch("pipeline.set_cached_claim"):
        results = run_pipeline_batch(claims, {}, [], tmp_path)

    # Only 1 request sent to the batch
    requests_sent = mock_client.messages.batches.create.call_args[1]["requests"]
    assert len(requests_sent) == 1
    assert requests_sent[0]["custom_id"] == "claim-1"
    # Cached result preserved at index 0
    assert results[0]["user_id"] == "user_001"


def test_run_pipeline_batch_all_cached_skips_api_entirely(tmp_path):
    """When every claim is cached, the batch API must not be called at all."""
    claims = [_sample_row("user_001")]
    cached_result = {**_sample_row("user_001"), **_good_verdict(),
                     "risk_flags": "none", "supporting_image_ids": "img_1"}
    mock_client = MagicMock()

    with patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", return_value=cached_result), \
         patch("pipeline.set_cached_claim"):
        results = run_pipeline_batch(claims, {}, [], tmp_path)

    mock_client.messages.batches.create.assert_not_called()
    assert results[0]["user_id"] == "user_001"


def test_run_pipeline_batch_errored_result_uses_fallback(tmp_path):
    """An errored batch result must produce a safe fallback row, not raise."""
    claims = [_sample_row("user_001")]
    batch_results = [_make_batch_error_result("claim-0", "server_error")]
    mock_client = _make_mock_client_with_batch(batch_results)

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim"):
        results = run_pipeline_batch(claims, {}, [], tmp_path)

    assert results[0]["claim_status"] == "not_enough_information"
    assert "manual_review_required" in results[0]["risk_flags"]


def test_run_pipeline_batch_no_tool_use_in_succeeded_uses_fallback(tmp_path):
    """A succeeded batch result with no tool_use block must use the safe fallback."""
    claims = [_sample_row("user_001")]
    # Build a succeeded result but with no tool_use block
    result = MagicMock()
    result.custom_id = "claim-0"
    result.result.type = "succeeded"
    message = MagicMock()
    text_block = MagicMock()
    text_block.type = "text"
    message.content = [text_block]
    result.result.message = message

    mock_client = _make_mock_client_with_batch([result])

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim"):
        results = run_pipeline_batch(claims, {}, [], tmp_path)

    assert results[0]["claim_status"] == "not_enough_information"


def test_run_pipeline_batch_caches_each_result(tmp_path):
    """Every result from the batch must be written to the claim cache."""
    claims = [_sample_row("user_001"), _sample_row("user_002")]
    verdict = _good_verdict()
    batch_results = [
        _make_batch_result("claim-0", verdict),
        _make_batch_result("claim-1", verdict),
    ]
    mock_client = _make_mock_client_with_batch(batch_results)
    mock_set_cache = MagicMock()

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim", mock_set_cache):
        run_pipeline_batch(claims, {}, [], tmp_path)

    assert mock_set_cache.call_count == 2


def test_run_pipeline_batch_uses_prompt_caching_in_requests(tmp_path):
    """Batch request params must include cache_control on system and tools."""
    claims = [_sample_row("user_001")]
    batch_results = [_make_batch_result("claim-0", _good_verdict())]
    mock_client = _make_mock_client_with_batch(batch_results)

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim"):
        run_pipeline_batch(claims, {}, [], tmp_path)

    requests_sent = mock_client.messages.batches.create.call_args[1]["requests"]
    params = requests_sent[0]["params"]
    assert isinstance(params["system"], list)
    assert params["system"][0].get("cache_control") == {"type": "ephemeral"}
    assert params["tools"][0].get("cache_control") == {"type": "ephemeral"}


def test_run_pipeline_batch_polls_until_ended(tmp_path):
    """If the first retrieve shows 'in_progress', polling must continue until 'ended'."""
    claims = [_sample_row("user_001")]
    batch_results = [_make_batch_result("claim-0", _good_verdict())]
    mock_client = MagicMock()

    in_progress_batch = MagicMock()
    in_progress_batch.id = "msgbatch_poll_test"
    in_progress_batch.processing_status = "in_progress"
    in_progress_batch.request_counts.processing = 1
    in_progress_batch.request_counts.succeeded = 0
    in_progress_batch.request_counts.errored = 0

    ended_batch = MagicMock()
    ended_batch.id = "msgbatch_poll_test"
    ended_batch.processing_status = "ended"
    ended_batch.request_counts.processing = 0
    ended_batch.request_counts.succeeded = 1
    ended_batch.request_counts.errored = 0

    mock_client.messages.batches.create.return_value = in_progress_batch
    mock_client.messages.batches.retrieve.side_effect = [in_progress_batch, ended_batch]
    mock_client.messages.batches.results.return_value = iter(batch_results)

    with patch("pipeline.load_images_as_b64", return_value=[]), \
         patch("pipeline._make_client", return_value=mock_client), \
         patch("pipeline.get_cached_claim", return_value=None), \
         patch("pipeline.set_cached_claim"), \
         patch("pipeline.time") as mock_time:
        run_pipeline_batch(claims, {}, [], tmp_path)

    # time.sleep must be called at least once since we had an in_progress poll
    mock_time.sleep.assert_called()
    assert mock_client.messages.batches.retrieve.call_count == 2
