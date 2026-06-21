"""Unit tests for claim_cache.py — per-claim result caching."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from claim_cache import (
    get_cached_claim,
    set_cached_claim,
    cache_size,
    _claim_key,
)


def _row(user_id="user_001", image_paths="images/test/c1/img_1.jpg",
         user_claim="My car is dented.", claim_object="car") -> dict:
    return {
        "user_id": user_id,
        "image_paths": image_paths,
        "user_claim": user_claim,
        "claim_object": claim_object,
    }


def _result(status="supported") -> dict:
    return {
        "user_id": "user_001",
        "image_paths": "images/test/c1/img_1.jpg",
        "user_claim": "My car is dented.",
        "claim_object": "car",
        "claim_status": status,
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Dent visible.",
        "risk_flags": "none",
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status_justification": "img_1 shows dent.",
        "supporting_image_ids": "img_1",
        "valid_image": True,
        "severity": "medium",
    }


# -- _claim_key ---------------------------------------------------------------

def test_claim_key_returns_string():
    assert isinstance(_claim_key(_row()), str)


def test_claim_key_is_stable():
    assert _claim_key(_row()) == _claim_key(_row())


def test_claim_key_differs_on_user_id():
    assert _claim_key(_row(user_id="user_001")) != _claim_key(_row(user_id="user_002"))


def test_claim_key_differs_on_image_paths():
    r1 = _row(image_paths="images/test/c1/img_1.jpg")
    r2 = _row(image_paths="images/test/c1/img_2.jpg")
    assert _claim_key(r1) != _claim_key(r2)


def test_claim_key_differs_on_claim_text():
    r1 = _row(user_claim="My bumper is dented.")
    r2 = _row(user_claim="My windshield is cracked.")
    assert _claim_key(r1) != _claim_key(r2)


def test_claim_key_never_contains_raw_text():
    key = _claim_key(_row(user_claim="top-secret info"))
    assert "top-secret info" not in key


# -- get / set / cache_size ---------------------------------------------------

def test_get_returns_none_when_no_cache(tmp_path):
    with patch("claim_cache._cache_path", return_value=tmp_path / "claims.json"):
        assert get_cached_claim("a", _row()) is None


def test_set_then_get_roundtrip(tmp_path):
    cache_file = tmp_path / "claims.json"
    expected = _result("supported")
    with patch("claim_cache._cache_path", return_value=cache_file):
        set_cached_claim("a", _row(), expected)
        got = get_cached_claim("a", _row())
    assert got is not None
    assert got["claim_status"] == "supported"


def test_strategies_are_isolated(tmp_path):
    cache_file = tmp_path / "claims.json"
    row = _row()
    with patch("claim_cache._cache_path", return_value=cache_file):
        set_cached_claim("a", row, _result("supported"))
        # strategy b should not see strategy a's result
        assert get_cached_claim("b", row) is None


def test_two_different_claims_are_separate(tmp_path):
    cache_file = tmp_path / "claims.json"
    row1 = _row(user_id="user_001")
    row2 = _row(user_id="user_002")
    with patch("claim_cache._cache_path", return_value=cache_file):
        set_cached_claim("a", row1, _result("supported"))
        set_cached_claim("a", row2, _result("contradicted"))
        assert get_cached_claim("a", row1)["claim_status"] == "supported"
        assert get_cached_claim("a", row2)["claim_status"] == "contradicted"


def test_cache_size_zero_when_empty(tmp_path):
    cache_file = tmp_path / "claims.json"
    with patch("claim_cache._cache_path", return_value=cache_file):
        assert cache_size("a") == 0


def test_cache_size_increments(tmp_path):
    cache_file = tmp_path / "claims.json"
    with patch("claim_cache._cache_path", return_value=cache_file):
        set_cached_claim("a", _row(user_id="u1"), _result())
        set_cached_claim("a", _row(user_id="u2"), _result())
        assert cache_size("a") == 2


def test_overwrite_updates_result(tmp_path):
    cache_file = tmp_path / "claims.json"
    row = _row()
    with patch("claim_cache._cache_path", return_value=cache_file):
        set_cached_claim("a", row, _result("supported"))
        set_cached_claim("a", row, _result("contradicted"))
        got = get_cached_claim("a", row)
    assert got["claim_status"] == "contradicted"


def test_cache_persists_across_instances(tmp_path):
    """Simulate two separate pipeline invocations sharing the same cache file."""
    cache_file = tmp_path / "claims.json"
    row = _row()
    with patch("claim_cache._cache_path", return_value=cache_file):
        set_cached_claim("a", row, _result("supported"))
    # New 'invocation' — load_cache is called fresh
    with patch("claim_cache._cache_path", return_value=cache_file):
        got = get_cached_claim("a", row)
    assert got is not None
    assert got["claim_status"] == "supported"
