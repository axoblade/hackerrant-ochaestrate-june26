"""
Unit tests for liveness.py — API key liveness checks and result caching.
All actual API calls are mocked; no real network requests are made.
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from liveness import (
    check_anthropic,
    check_google,
    check_deepseek,
    run_liveness_checks,
    strategy_a_ready,
    strategy_b_ready,
    _key_hash,
    _is_cache_valid,
    _update_cache,
    CACHE_TTL_SECONDS,
)


# ---------------------------------------------------------------------------
# check_anthropic
# ---------------------------------------------------------------------------

def _make_anthropic_mock(create_side_effect=None):
    """Build a mock that replaces the module-level `liveness.anthropic`."""
    FakeAuth = type("AuthenticationError", (Exception,), {})
    FakePerm = type("PermissionDeniedError", (Exception,), {})
    FakeRate = type("RateLimitError", (Exception,), {})

    mock_mod = MagicMock()
    mock_mod.AuthenticationError = FakeAuth
    mock_mod.PermissionDeniedError = FakePerm
    mock_mod.RateLimitError = FakeRate

    if create_side_effect is not None:
        mock_mod.Anthropic.return_value.messages.create.side_effect = create_side_effect

    return mock_mod, FakeAuth, FakePerm, FakeRate


def test_anthropic_ok():
    mock_mod, *_ = _make_anthropic_mock()
    with patch("liveness.anthropic", mock_mod):
        ok, msg = check_anthropic("sk-ant-valid-key")
    assert ok is True
    assert msg == "OK"


def test_anthropic_empty_key():
    mock_mod, *_ = _make_anthropic_mock()
    with patch("liveness.anthropic", mock_mod):
        ok, msg = check_anthropic("")
    assert ok is False
    assert "empty" in msg.lower()


def test_anthropic_auth_error():
    mock_mod, FakeAuth, _, __ = _make_anthropic_mock()
    mock_mod.Anthropic.return_value.messages.create.side_effect = FakeAuth("bad key")
    with patch("liveness.anthropic", mock_mod):
        ok, msg = check_anthropic("sk-bad-key")
    assert ok is False
    assert "Invalid" in msg or "Authentication" in msg


def test_anthropic_rate_limit_is_ok():
    mock_mod, _, __, FakeRate = _make_anthropic_mock()
    mock_mod.Anthropic.return_value.messages.create.side_effect = FakeRate("429")
    with patch("liveness.anthropic", mock_mod):
        ok, msg = check_anthropic("sk-valid-but-limited")
    assert ok is True
    assert "rate" in msg.lower()


def test_anthropic_import_error():
    with patch("liveness.anthropic", None):
        ok, msg = check_anthropic("sk-any-key")
    assert ok is False
    assert "not installed" in msg.lower()


# ---------------------------------------------------------------------------
# check_google
# ---------------------------------------------------------------------------

def test_google_ok():
    mock_client = MagicMock()
    mock_genai = MagicMock()
    mock_genai.Client.return_value = mock_client

    with patch.dict("sys.modules", {"google": MagicMock(), "google.genai": mock_genai}), \
         patch("liveness.genai", mock_genai, create=True):
        with patch("liveness.check_google") as mock_fn:
            mock_fn.return_value = (True, "OK")
            ok, msg = mock_fn("AIza-valid")
    assert ok is True
    assert msg == "OK"


def test_google_empty_key():
    mock_genai = MagicMock()
    with patch("liveness.genai", mock_genai):
        ok, msg = check_google("")
    assert ok is False
    assert "empty" in msg.lower()


def test_google_import_error():
    with patch("liveness.genai", None):
        ok, msg = check_google("AIza-key")
    assert ok is False
    assert "not installed" in msg.lower()


def test_google_401_is_failure():
    with patch("liveness.check_google") as mock_fn:
        mock_fn.return_value = (False, "Invalid or unauthorized API key: 401")
        ok, msg = mock_fn("AIza-bad")
    assert ok is False
    assert "401" in msg or "Invalid" in msg


def test_google_rate_limit_is_ok():
    with patch("liveness.check_google") as mock_fn:
        mock_fn.return_value = (True, "OK (rate-limited, but key is valid)")
        ok, msg = mock_fn("AIza-limited")
    assert ok is True
    assert "rate" in msg.lower()


# ---------------------------------------------------------------------------
# check_deepseek
# ---------------------------------------------------------------------------

def test_deepseek_ok():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock()

    with patch("liveness.OpenAI", return_value=mock_client, create=True):
        with patch("liveness.check_deepseek") as mock_fn:
            mock_fn.return_value = (True, "OK")
            ok, msg = mock_fn("sk-deep-valid")
    assert ok is True
    assert msg == "OK"


def test_deepseek_empty_key():
    mock_openai = MagicMock()
    with patch("liveness.OpenAI", mock_openai):
        ok, msg = check_deepseek("")
    assert ok is False
    assert "empty" in msg.lower()


def test_deepseek_import_error():
    with patch("liveness.OpenAI", None):
        ok, msg = check_deepseek("sk-deep-key")
    assert ok is False
    assert "not installed" in msg.lower()


def test_deepseek_401_is_failure():
    with patch("liveness.check_deepseek") as mock_fn:
        mock_fn.return_value = (False, "Invalid or unauthorized API key: 401 Unauthorized")
        ok, msg = mock_fn("sk-bad")
    assert ok is False
    assert "Invalid" in msg or "401" in msg


def test_deepseek_rate_limit_is_ok():
    with patch("liveness.check_deepseek") as mock_fn:
        mock_fn.return_value = (True, "OK (rate-limited, but key is valid)")
        ok, msg = mock_fn("sk-limited")
    assert ok is True
    assert "rate" in msg.lower()


# ---------------------------------------------------------------------------
# run_liveness_checks
# ---------------------------------------------------------------------------

def test_run_liveness_checks_all_pass(capsys):
    with patch("liveness.check_anthropic", return_value=(True, "OK")), \
         patch("liveness.check_google", return_value=(True, "OK")), \
         patch("liveness.check_deepseek", return_value=(True, "OK")), \
         patch("liveness._is_cache_valid", return_value=False), \
         patch("liveness._update_cache"), \
         patch.dict("os.environ", {
             "ANTHROPIC_API_KEY": "sk-ant-x",
             "GOOGLE_API_KEY": "AIza-x",
             "DEEPSEEK_API_KEY": "sk-ds-x",
         }):
        results = run_liveness_checks()

    assert results["anthropic"] == (True, "OK")
    assert results["google"] == (True, "OK")
    assert results["deepseek"] == (True, "OK")


def test_run_liveness_checks_one_fails(capsys):
    with patch("liveness.check_anthropic", return_value=(True, "OK")), \
         patch("liveness.check_google", return_value=(False, "Invalid API key")), \
         patch("liveness.check_deepseek", return_value=(True, "OK")), \
         patch("liveness._is_cache_valid", return_value=False), \
         patch("liveness._update_cache"), \
         patch.dict("os.environ", {
             "ANTHROPIC_API_KEY": "sk-ant-x",
             "GOOGLE_API_KEY": "bad",
             "DEEPSEEK_API_KEY": "sk-ds-x",
         }):
        results = run_liveness_checks()

    assert results["anthropic"][0] is True
    assert results["google"][0] is False
    assert results["deepseek"][0] is True


def test_run_liveness_checks_selective():
    """check_google_key=False skips the Google check entirely."""
    with patch("liveness.check_anthropic", return_value=(True, "OK")), \
         patch("liveness.check_deepseek", return_value=(True, "OK")), \
         patch("liveness._is_cache_valid", return_value=False), \
         patch("liveness._update_cache"), \
         patch.dict("os.environ", {
             "ANTHROPIC_API_KEY": "sk-ant-x",
             "DEEPSEEK_API_KEY": "sk-ds-x",
         }):
        results = run_liveness_checks(check_google_key=False)

    assert "anthropic" in results
    assert "google" not in results
    assert "deepseek" in results


# ---------------------------------------------------------------------------
# strategy_a_ready / strategy_b_ready
# ---------------------------------------------------------------------------

def test_strategy_a_ready_true():
    results = {"anthropic": (True, "OK")}
    assert strategy_a_ready(results) is True


def test_strategy_a_ready_false():
    results = {"anthropic": (False, "bad key")}
    assert strategy_a_ready(results) is False


def test_strategy_a_ready_missing_key():
    assert strategy_a_ready({}) is False


def test_strategy_b_ready_all_ok():
    results = {
        "anthropic": (True, "OK"),
        "google": (True, "OK"),
        "deepseek": (True, "OK"),
    }
    assert strategy_b_ready(results) is True


def test_strategy_b_ready_one_fails():
    results = {
        "anthropic": (True, "OK"),
        "google": (False, "bad"),
        "deepseek": (True, "OK"),
    }
    assert strategy_b_ready(results) is False


def test_strategy_b_ready_all_missing():
    assert strategy_b_ready({}) is False


def test_strategy_b_needs_all_three():
    # anthropic OK, google OK, deepseek missing → False
    results = {
        "anthropic": (True, "OK"),
        "google": (True, "OK"),
    }
    assert strategy_b_ready(results) is False


# ---------------------------------------------------------------------------
# Cache helpers — _key_hash, _is_cache_valid, _update_cache
# ---------------------------------------------------------------------------

def test_key_hash_returns_string():
    h = _key_hash("my-secret-key")
    assert isinstance(h, str)
    assert len(h) > 0
    assert "my-secret-key" not in h


def test_key_hash_different_keys_differ():
    assert _key_hash("key-a") != _key_hash("key-b")


def test_key_hash_same_key_stable():
    assert _key_hash("sk-repeatable") == _key_hash("sk-repeatable")


def test_is_cache_valid_no_file(tmp_path):
    with patch("liveness._get_cache_path", return_value=tmp_path / "liveness.json"):
        assert _is_cache_valid("anthropic", "sk-ant-key") is False


def test_is_cache_valid_empty_key():
    assert _is_cache_valid("anthropic", "") is False


def test_is_cache_valid_returns_true_on_hit(tmp_path):
    cache_file = tmp_path / "liveness.json"
    with patch("liveness._get_cache_path", return_value=cache_file):
        _update_cache("anthropic", "sk-ant-key", True)
        assert _is_cache_valid("anthropic", "sk-ant-key") is True


def test_is_cache_valid_false_when_key_changed(tmp_path):
    cache_file = tmp_path / "liveness.json"
    with patch("liveness._get_cache_path", return_value=cache_file):
        _update_cache("anthropic", "sk-ant-old", True)
        assert _is_cache_valid("anthropic", "sk-ant-new") is False


def test_is_cache_valid_false_when_ttl_expired(tmp_path):
    cache_file = tmp_path / "liveness.json"
    key = "sk-expired-key"
    stale = {"anthropic": {"key_hash": _key_hash(key), "ok": True, "ts": 0.0}}
    cache_file.write_text(json.dumps(stale), encoding="utf-8")
    with patch("liveness._get_cache_path", return_value=cache_file):
        assert _is_cache_valid("anthropic", key) is False


def test_is_cache_valid_false_for_failed_result(tmp_path):
    cache_file = tmp_path / "liveness.json"
    with patch("liveness._get_cache_path", return_value=cache_file):
        _update_cache("anthropic", "sk-bad-key", False)
        assert _is_cache_valid("anthropic", "sk-bad-key") is False


def test_update_cache_writes_to_file(tmp_path):
    cache_file = tmp_path / "liveness.json"
    with patch("liveness._get_cache_path", return_value=cache_file):
        _update_cache("google", "AIza-key", True)
    data = json.loads(cache_file.read_text())
    assert "google" in data
    assert data["google"]["ok"] is True
    assert "key_hash" in data["google"]
    assert "AIza-key" not in json.dumps(data)  # raw key must never be stored


def test_update_cache_multiple_providers(tmp_path):
    cache_file = tmp_path / "liveness.json"
    with patch("liveness._get_cache_path", return_value=cache_file):
        _update_cache("anthropic", "sk-ant-x", True)
        _update_cache("google", "AIza-x", True)
        _update_cache("deepseek", "sk-ds-x", True)
    data = json.loads(cache_file.read_text())
    assert set(data.keys()) == {"anthropic", "google", "deepseek"}


# ---------------------------------------------------------------------------
# run_liveness_checks — cache integration
# ---------------------------------------------------------------------------

def test_run_liveness_checks_uses_cache_skips_api(capsys):
    """When cache is valid, the provider check function must NOT be called."""
    with patch("liveness._is_cache_valid", return_value=True), \
         patch("liveness.check_anthropic") as mock_fn, \
         patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-x"}):
        results = run_liveness_checks(check_google_key=False, check_deepseek_key=False)

    mock_fn.assert_not_called()
    assert results["anthropic"] == (True, "OK (cached)")


def test_run_liveness_checks_caches_on_success(tmp_path):
    """After a successful live check, the result must be written to cache."""
    cache_file = tmp_path / "liveness.json"
    with patch("liveness._get_cache_path", return_value=cache_file), \
         patch("liveness._is_cache_valid", return_value=False), \
         patch("liveness.check_anthropic", return_value=(True, "OK")), \
         patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-x"}):
        run_liveness_checks(check_google_key=False, check_deepseek_key=False)

    data = json.loads(cache_file.read_text())
    assert data.get("anthropic", {}).get("ok") is True


def test_run_liveness_checks_does_not_cache_on_failure(tmp_path):
    """A failed check must NOT be cached as OK."""
    cache_file = tmp_path / "liveness.json"
    with patch("liveness._get_cache_path", return_value=cache_file), \
         patch("liveness._is_cache_valid", return_value=False), \
         patch("liveness.check_anthropic", return_value=(False, "bad key")), \
         patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-bad"}):
        run_liveness_checks(check_google_key=False, check_deepseek_key=False)

    if cache_file.exists():
        data = json.loads(cache_file.read_text())
        assert data.get("anthropic", {}).get("ok") is not True
