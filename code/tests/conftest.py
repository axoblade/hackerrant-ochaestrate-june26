"""
conftest.py — Shared pytest fixtures.

Patches out the claim cache for all unit tests so that cached results from
one test do not bleed into another. Real cache I/O belongs only to integration
/ end-to-end runs; unit tests should always exercise the full mock path.
"""

from __future__ import annotations

import sys
from unittest.mock import patch, MagicMock

import pytest


@pytest.fixture(autouse=True)
def _disable_claim_cache():
    """
    Replace get_cached_claim / set_cached_claim with no-ops for every test.

    - get_cached_claim always returns None  → cache miss, full pipeline runs.
    - set_cached_claim does nothing          → no state bleeds between tests.

    We patch the claim_cache module itself plus any already-imported callers
    (pipeline, strategy_b). We use sys.modules to check whether the caller
    module is already loaded before trying to patch its namespace — this
    avoids importing heavy modules (which require 'anthropic', etc.) just
    to set up the fixture.
    """
    patches = [
        patch("claim_cache.get_cached_claim", return_value=None),
        patch("claim_cache.set_cached_claim", return_value=None),
    ]

    # Only patch pipeline / strategy_b namespaces if those modules are already
    # loaded in this process (they will be for tests that import them).
    if "pipeline" in sys.modules:
        patches.append(patch("pipeline.get_cached_claim", return_value=None))
        patches.append(patch("pipeline.set_cached_claim", return_value=None))
    if "strategy_b" in sys.modules:
        patches.append(patch("strategy_b.get_cached_claim", return_value=None))
        patches.append(patch("strategy_b.set_cached_claim", return_value=None))

    started = []
    for p in patches:
        started.append(p.__enter__())
    yield
    for p in reversed(patches):
        p.__exit__(None, None, None)
