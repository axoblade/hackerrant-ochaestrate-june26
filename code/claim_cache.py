"""
claim_cache.py — Per-claim result cache.

Caches verdict dicts so re-running the pipeline skips API calls for
claims that were already processed. Cache is keyed by SHA-256 of the
four input fields (user_id, image_paths, user_claim, claim_object)
and namespaced per strategy so A and B results do not collide.

Cache file: ~/.cache/hackerrank_orchestrate/claims.json
To invalidate: delete that file or the strategy key inside it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _cache_path() -> Path:
    cache_dir = Path.home() / ".cache" / "hackerrank_orchestrate"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "claims.json"


def _claim_key(row: dict) -> str:
    raw = "|".join([
        row.get("user_id", ""),
        row.get("image_paths", ""),
        row.get("user_claim", ""),
        row.get("claim_object", ""),
    ])
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _load() -> dict:
    try:
        with open(_cache_path(), encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save(cache: dict) -> None:
    try:
        with open(_cache_path(), "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except OSError:
        pass


def get_cached_claim(strategy: str, row: dict) -> dict | None:
    """Return a previously stored result dict, or None if not cached."""
    return _load().get(strategy, {}).get(_claim_key(row))


def set_cached_claim(strategy: str, row: dict, result: dict) -> None:
    """Store a result dict in the cache for future runs."""
    cache = _load()
    if strategy not in cache:
        cache[strategy] = {}
    cache[strategy][_claim_key(row)] = result
    _save(cache)


def cache_size(strategy: str) -> int:
    """Return number of cached results for a given strategy."""
    return len(_load().get(strategy, {}))
