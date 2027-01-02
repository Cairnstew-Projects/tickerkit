"""Tests for the SQLite disk cache: bounded, TTL + LRU, git-trackable bytes."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pickle

import pytest

from tickerkit import Cache, CacheLimits, CacheWithAge, MemoryCache, NullCache, SQLiteCache


def _cache(tmp_path, **limits) -> SQLiteCache:
    return SQLiteCache(
        tmp_path / "cache.sqlite3",
        limits=CacheLimits(**limits),
    )


async def test_protocol_conformance() -> None:
    assert isinstance(SQLiteCache, Cache)
    assert isinstance(MemoryCache(), Cache)
    assert isinstance(NullCache(), Cache)
    # All built-in caches can report a hit's age for provenance.
    assert isinstance(MemoryCache(), CacheWithAge)
    assert isinstance(NullCache(), CacheWithAge)


@pytest.mark.parametrize("kwargs", [{"max_entries": 0}, {"max_entries": -1}, {"max_bytes": 0}, {"max_bytes": -1}, {"max_entries": True}])
def test_cache_limits_reject_invalid_bounds(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must be a positive integer"):
        CacheLimits(**kwargs)  # type: ignore[arg-type]


async def test_json_roundtrip(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("k", {"a": [1, 2, {"b": None}], "c": "x"}, ttl=60)
        assert await cache.get("k") == {"a": [1, 2, {"b": None}], "c": "x"}
    finally:
        cache.close()


async def test_missing_key_returns_none(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        assert await cache.get("nope") is None
    finally:
        cache.close()


async def test_ttl_expiry(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("k", "v", ttl=0.05)
        assert await cache.get("k") == "v"
        await asyncio.sleep(0.07)
        assert await cache.get("k") is None
        assert len(cache) == 0
    finally:
        cache.close()


async def test_negative_ttl_is_immortal(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("k", "history-bytes", ttl=-1)
        await asyncio.sleep(0.05)
        assert await cache.get("k") == "history-bytes"
    finally:
        cache.close()


async def test_non_finite_ttl_is_rejected(tmp_path) -> None:
    cache = _cache(tmp_path)
    memory = MemoryCache()
    try:
        for target in (cache, memory):
            for bad in (float("nan"), float("inf")):
                with pytest.raises(ValueError, match="finite"):
                    await target.set("k", "v", ttl=bad)
    finally:
        cache.close()


async def test_zero_ttl_expires_immediately(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("k", "v", ttl=0)
        assert await cache.get("k") is None
    finally:
        cache.close()


async def test_none_value_is_stored(tmp_path) -> None:
    # Matches MemoryCache semantics: a stored None is indistinguishable from a miss to
    # callers (ProviderContext.cached() keys off `is not None`), but it is stored.
    cache = _cache(tmp_path)
    try:
        await cache.set("k", None, ttl=60)
        assert len(cache) == 1
        assert await cache.get("k") is None
    finally:
        cache.close()


async def test_max_entries_lru_eviction(tmp_path) -> None:
    cache = _cache(tmp_path, max_entries=3)
    try:
        for i in range(3):
            await cache.set(f"k{i}", f"v{i}", ttl=-1)
        # touch k0 so it is the most recent
        assert await cache.get("k0") == "v0"
        await cache.set("k3", "v3", ttl=-1)
        assert len(cache) == 3
        assert await cache.get("k0") == "v0"  # survived via LRU bump
        assert await cache.get("k1") is None  # evicted first
        assert await cache.get("k2") == "v2"
        assert await cache.get("k3") == "v3"
    finally:
        cache.close()


async def test_max_bytes_eviction(tmp_path) -> None:
    cache = _cache(tmp_path, max_bytes=4096)
    try:
        # ~3 KiB each -> only one or two fit under 4096 bytes
        big = {"blob": "x" * 3000}
        await cache.set("a", big, ttl=-1)
        await cache.set("b", big, ttl=-1)
        s = cache.stats()
        assert s["bytes"] <= s["max_bytes"], s
        # the older entry (a) was evicted in favour of b because set bumps b's recency
        assert await cache.get("a") is None
        assert await cache.get("b") == big
    finally:
        cache.close()


async def test_clear(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("a", 1, ttl=60)
        await cache.set("b", 2, ttl=60)
        await cache.clear()
        assert len(cache) == 0
        assert cache.stats()["entries"] == 0
    finally:
        cache.close()


async def test_persistence_across_reopen(tmp_path) -> None:
    path = tmp_path / "cache.sqlite3"
    first = SQLiteCache(path)
    await first.set("k", {"persisted": True}, ttl=3600)
    first.close()

    second = SQLiteCache(path)
    try:
        assert await second.get("k") == {"persisted": True}
    finally:
        second.close()


async def test_pickle_fallback_for_non_json(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        value = {"dt": __import__("datetime").datetime(2024, 1, 1)}
        await cache.set("k", value, ttl=60)
        assert await cache.get("k") == value
    finally:
        cache.close()


async def test_pickle_payload_cannot_import_arbitrary_globals(tmp_path) -> None:
    """A committed cache file is untrusted; loading it must not execute code."""
    cache = _cache(tmp_path)
    try:
        payload = base64.b64encode(pickle.dumps(os.system)).decode("ascii")
        with cache._lock:
            cache._conn.execute(
                "INSERT OR REPLACE INTO entries("
                "key, payload, payload_format, ttl, stored_ms, last_used_ms"
                ") VALUES (?, ?, 'pickle', -1, 0, 0)",
                ("evil", payload),
            )
            cache._conn.commit()
        with pytest.raises(pickle.UnpicklingError):
            await cache.get("evil")
    finally:
        cache.close()


async def test_canonical_json_bytes_are_deterministic(tmp_path) -> None:
    """The same data must produce identical stored bytes (git-friendly)."""
    cache = _cache(tmp_path)
    try:
        for _ in range(2):
            await cache.set(
                "k",
                {"z": [3, 1, {"a": 1}], "a": "x"},
                ttl=60,
            )
        with cache._lock:
            row = cache._conn.execute(
                "SELECT payload, payload_format FROM entries WHERE key = 'k'"
            ).fetchone()
        assert row["payload_format"] == "json"
        parsed = json.loads(row["payload"])
        assert parsed == {"z": [3, 1, {"a": 1}], "a": "x"}
        assert row["payload"] == json.dumps(
            {"z": [3, 1, {"a": 1}], "a": "x"}, sort_keys=True, separators=(",", ":")
        )
    finally:
        cache.close()


async def test_expired_entries_are_pruned_before_lru(tmp_path) -> None:
    cache = _cache(tmp_path, max_entries=2)
    try:
        await cache.set("old", "v", ttl=0.01)
        await asyncio.sleep(0.02)
        await cache.set("keep1", "v", ttl=-1)
        await cache.set("keep2", "v", ttl=-1)
        # Expired entry removed first; immortal ones fit within the limit.
        assert await cache.get("old") is None
        assert len(cache) == 2
    finally:
        cache.close()


async def test_file_shrinks_after_prune(tmp_path) -> None:
    """auto_vacuum keeps the committed artifact small."""
    cache = _cache(tmp_path, max_entries=500)
    path = tmp_path / "cache.sqlite3"
    try:
        for i in range(200):
            await cache.set(f"k{i}", "x" * 1000, ttl=0.01)
        await asyncio.sleep(0.02)
        cache.prune()
        size = path.stat().st_size
        assert size < 64 * 1024, f"file should shrink after prune, got {size} bytes"
        assert len(cache) == 0
    finally:
        cache.close()


async def test_concurrent_set_smoke(tmp_path) -> None:
    cache = _cache(tmp_path, max_entries=100)
    try:
        await asyncio.gather(
            *(cache.set(f"k{i}", i, ttl=-1) for i in range(50))
        )
        assert len(cache) == 50
        assert await cache.get("k49") == 49
    finally:
        cache.close()


async def test_just_written_entry_survives_its_own_eviction(tmp_path) -> None:
    """A single oversized write (e.g. DefiLlama's protocols list) must not shed
    itself: older entries around it are evicted, it is kept."""
    cache = _cache(tmp_path, max_bytes=4096)
    try:
        big = {"blob": "x" * 3000}
        await cache.set("younger_other", {"blob": "z" * 1500}, ttl=-1)
        await cache.set("big_list", big, ttl=-1)
        # youngest other was written right before big_list, so with plain LRU it would
        # be shed first; the protection rule keeps big_list regardless.
        assert await cache.get("big_list") == big
        s = cache.stats()
        assert s["bytes"] <= s["max_bytes"], s
    finally:
        cache.close()


async def test_oversized_single_entry_is_stored_and_does_not_loop(tmp_path) -> None:
    """A value that alone exceeds max_bytes is still stored (bounded by the entry
    itself); the eviction loop must not spin forever."""
    cache = _cache(tmp_path, max_bytes=1024)
    try:
        big = {"blob": "x" * 5000}
        await cache.set("huge", big, ttl=-1)
        assert await cache.get("huge") == big
    finally:
        cache.close()

async def test_get_meta_reports_age(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("k", {"v": 1}, ttl=60)
        value, age = await cache.get_meta("k")
        assert value == {"v": 1}
        assert age is not None and 0.0 <= age < 5.0
        assert await cache.get_meta("missing") == (None, None)
    finally:
        cache.close()


async def test_memory_cache_reports_age() -> None:
    cache = MemoryCache()
    await cache.set("k", "v", ttl=60)
    value, age = await cache.get_meta("k")
    assert value == "v"
    assert age is not None and age >= 0.0
    assert await cache.get_meta("missing") == (None, None)


async def test_stats_counts_ttl_entries(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("live", 1, ttl=60)
        await cache.set("immortal", 2, ttl=-1)
        stats = cache.stats()
        assert stats["ttl_entries"] == 1
        assert "expiring_entries" not in stats
    finally:
        cache.close()


async def test_nan_falls_back_to_pickle_not_invalid_json(tmp_path) -> None:
    import math
    import sqlite3

    cache = _cache(tmp_path)
    try:
        await cache.set("nan", float("nan"), ttl=60)
        value = await cache.get("nan")
        assert isinstance(value, float) and math.isnan(value)
        with sqlite3.connect(tmp_path / "cache.sqlite3") as db:
            fmt = db.execute(
                "SELECT payload_format FROM entries WHERE key = 'nan'"
            ).fetchone()[0]
        assert fmt == "pickle", "NaN must never be written as non-RFC JSON"
    finally:
        cache.close()


async def test_prune_older_than_removes_immortal_entries(tmp_path) -> None:
    """Plain prune cannot age out ttl=-1 saved queries; older_than_seconds can."""
    cache = _cache(tmp_path)
    try:
        await cache.set("immortal", {"v": 1}, ttl=-1)
        await cache.set("expired", {"v": 2}, ttl=0)
        # Nothing is old enough yet, so the immortal row survives a plain prune.
        cache.prune()
        assert await cache.get("immortal") == {"v": 1}

        stats = cache.prune(older_than_seconds=0)
        assert stats["entries"] == 0
        assert await cache.get("immortal") is None
    finally:
        cache.close()


async def test_prune_older_than_keeps_recent_entries(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("fresh", {"v": 1}, ttl=-1)
        stats = cache.prune(older_than_seconds=3600)
        assert stats["entries"] == 1
        assert await cache.get("fresh") == {"v": 1}
    finally:
        cache.close()


def test_cli_cache_respects_configured_limits(
    tmp_path, monkeypatch, capsys
) -> None:
    """The cache commands must use the same env bounds as TickerKit's cache."""
    from tickerkit import cli

    path = tmp_path / "cache.sqlite3"
    cache = SQLiteCache(path)
    try:
        for i in range(5):
            asyncio.run(cache.set(f"k{i}", i, ttl=-1))
    finally:
        cache.close()

    monkeypatch.setenv("TICKERKIT_CACHE_MAX_ENTRIES", "3")
    assert cli.main(["cache", "stats", "--path", str(path)]) == 0
    assert "max 3 /" in capsys.readouterr().out

    assert cli.main(["cache", "prune", "--path", str(path)]) == 0
    cache = SQLiteCache(path)
    try:
        assert len(cache) == 3
    finally:
        cache.close()


def test_cli_cache_list_shows_keys_and_supports_json(tmp_path, capsys) -> None:
    """Cache list exposes what is stored, sorted by key, without bumping LRU recency."""
    from tickerkit import cli

    path = tmp_path / "cache.sqlite3"
    cache = SQLiteCache(path)
    try:
        asyncio.run(cache.set("z:live", {"v": 1}, ttl=60))
        asyncio.run(cache.set("a:saved", {"v": 2}, ttl=-1))
    finally:
        cache.close()

    assert cli.main(["cache", "list", "--path", str(path)]) == 0
    out = capsys.readouterr().out
    assert "a:saved" in out and "immortal" in out
    assert "z:live" in out and "expires in" in out
    assert out.index("a:saved") < out.index("z:live")

    assert cli.main(["cache", "list", "--json", "--path", str(path)]) == 0
    entries = json.loads(capsys.readouterr().out)
    assert [row["key"] for row in entries] == ["a:saved", "z:live"]
    assert entries[0]["expires_in_seconds"] is None
    assert entries[1]["expires_in_seconds"] is not None
    assert entries[1]["bytes"] > 0


def test_cli_cache_delete_removes_only_the_named_key(tmp_path, capsys) -> None:
    """`cache delete KEY` drops one entry — including an immortal saved query."""
    from tickerkit import cli

    path = tmp_path / "cache.sqlite3"
    cache = SQLiteCache(path)
    try:
        asyncio.run(cache.set("z:live", {"v": 1}, ttl=60))
        asyncio.run(cache.set("a:saved", {"v": 2}, ttl=-1))
    finally:
        cache.close()

    assert cli.main(["cache", "delete", "z:live", "--path", str(path)]) == 0
    assert "z:live" in capsys.readouterr().out

    cache = SQLiteCache(path)
    try:
        assert asyncio.run(cache.get("z:live")) is None
        assert asyncio.run(cache.get("a:saved")) == {"v": 2}
    finally:
        cache.close()

    assert cli.main(["cache", "delete", "nope", "--path", str(path)]) == 1
    assert "nope" in capsys.readouterr().err
    assert cli.main(["cache", "delete", "--path", str(path)]) == 2
    capsys.readouterr()
    assert cli.main(["cache", "list", "extra", "--path", str(path)]) == 2
    capsys.readouterr()


def test_cli_cache_stats_json_reports_the_stats_dict(tmp_path, capsys) -> None:
    """Scripts can read cache stats as JSON instead of scraping the human line."""
    from tickerkit import cli

    path = tmp_path / "cache.sqlite3"
    cache = SQLiteCache(path)
    try:
        asyncio.run(cache.set("live", {"v": 1}, ttl=60))
        asyncio.run(cache.set("immortal", {"v": 2}, ttl=-1))
    finally:
        cache.close()

    assert cli.main(["cache", "stats", "--json", "--path", str(path)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["path"] == str(path)
    assert stats["entries"] == 2
    assert stats["ttl_entries"] == 1
    assert stats["expired_now"] == 0
    assert stats["max_entries"] == 2000
    assert stats["bytes"] > 0


async def test_prune_rejects_negative_or_non_finite_age(tmp_path) -> None:
    cache = _cache(tmp_path)
    try:
        await cache.set("keep", {"v": 1}, ttl=-1)
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite non-negative"):
                cache.prune(older_than_seconds=bad)
        assert await cache.get("keep") == {"v": 1}
    finally:
        cache.close()


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "not-a-number"])
def test_cli_cache_prune_rejects_invalid_age(tmp_path, capsys, value: str) -> None:
    from tickerkit import cli

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["cache", "prune", "--older-than", value, "--path", str(tmp_path / "c.sqlite3")])
    assert exc_info.value.code == 2
    capsys.readouterr()
