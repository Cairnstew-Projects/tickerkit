"""Partial-failure tolerance, the cache, and the HTTP retry policy."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from tickerkit.cache import MemoryCache, NullCache
from tickerkit.capabilities import Capability
from tickerkit.config import Config
from tickerkit.core import TickerKit
from tickerkit.http import HttpClient, RateLimiter, RetryPolicy
from tickerkit.models import Identity, Market, Provenance, VenueTicker, utcnow
from tickerkit.providers.base import Provider
from tickerkit.providers.coingecko import DEMO_ROOT


class ExplodingProvider(Provider):
    """A provider that fails on every capability it claims."""

    name = "exploding"
    supports = frozenset(
        {Capability.META, Capability.VENUE_TICKER, Capability.ORDERBOOK, Capability.TRADES}
    )

    async def fetch_identity(self, asset: Any) -> Identity:
        raise RuntimeError("identity backend is down")

    async def fetch_venue_tickers(self, asset: Any) -> tuple[VenueTicker, ...]:
        raise TimeoutError("venue gateway timeout")

    async def fetch_orderbooks(self, asset: Any) -> tuple[Any, ...]:
        raise RuntimeError("orderbook backend is down")

    async def fetch_trades(self, asset: Any) -> tuple[Any, ...]:
        raise RuntimeError("trades backend is down")


class HealthyProvider(Provider):
    """A provider that returns a little of everything."""

    name = "healthy"
    supports = frozenset({Capability.RESOLVE, Capability.META, Capability.AGG_MARKET,
                          Capability.VENUE_TICKER})

    async def resolve(self, query: str) -> Any:
        from tickerkit.resolve import ResolvedAsset

        return ResolvedAsset(query=query, symbol=query.upper(), coingecko_id="bitcoin",
                             name="Bitcoin", market_cap=1.0)

    async def fetch_identity(self, asset: Any) -> Identity:
        return Identity(symbol="BTC", name="Bitcoin", coingecko_id="bitcoin")

    async def fetch_market(self, asset: Any) -> Market:
        return Market(quote_currency="USD", aggregated_price=81779.0, market_cap=1234.0)

    async def fetch_venue_tickers(self, asset: Any) -> tuple[VenueTicker, ...]:
        # Priced consistently with the fake aggregator above, so the snapshot is coherent.
        return (
            VenueTicker(exchange="healthy", symbol="BTC/USD", quote_currency="USD",
                        bid=81779.0, ask=81779.1, timestamp=utcnow()),
            VenueTicker(exchange="healthy2", symbol="BTC/USD", quote_currency="USD",
                        bid=81778.9, ask=81779.0, timestamp=utcnow()),
        )


@pytest.mark.asyncio
async def test_a_broken_provider_still_yields_a_valid_snapshot() -> None:
    """The headline guarantee: one provider failing must not fail the snapshot."""
    kit = TickerKit(Config(cache_enabled=False), providers=(HealthyProvider, ExplodingProvider))
    snap = await kit.get_ticker("BTC")

    assert snap.identity.coingecko_id == "bitcoin"
    assert snap.market.aggregated_price == 81779.0
    # market.price prefers the venue consensus and falls back to the aggregator.
    assert snap.market.price == snap.market.consensus_price
    assert snap.market.price == pytest.approx(81779.0, rel=1e-4)
    assert len(snap.venues) == 2

    # ``generated_at`` must be stamped after fetching, not before. A provider timestamp
    # captured during assembly would otherwise appear to come from the future.
    assert snap.generated_at >= max(
        v.timestamp for v in snap.venues if v.timestamp is not None
    )

    # Every failure is recorded, with enough detail to act on.
    providers_failed = {e.provider for e in snap.data_quality.errors}
    assert providers_failed == {"exploding"}
    assert {e.capability for e in snap.data_quality.errors} == {
        Capability.META,
        Capability.VENUE_TICKER,
        Capability.ORDERBOOK,
        Capability.TRADES,
    }
    types = {e.exception_type for e in snap.data_quality.errors}
    assert types == {"RuntimeError", "TimeoutError"}
    assert all(e.message for e in snap.data_quality.errors)
    assert all(e.occurred_at.tzinfo is not None for e in snap.data_quality.errors)


@pytest.mark.asyncio
async def test_errors_are_not_double_counted() -> None:
    kit = TickerKit(Config(cache_enabled=False), providers=(HealthyProvider, ExplodingProvider))
    snap = await kit.get_ticker("BTC")
    pairs = [(e.provider, e.capability) for e in snap.data_quality.errors]
    assert len(pairs) == len(set(pairs)), "each failing capability must appear once"


@pytest.mark.asyncio
async def test_all_providers_failing_still_returns_a_snapshot() -> None:
    kit = TickerKit(Config(cache_enabled=False), providers=(ExplodingProvider,))
    snap = await kit.get_ticker("NOTHING")

    assert snap.data_quality.errors
    assert snap.market.price is None
    # A missing price is explained, not silently zero.
    assert any(m.field == "market.price" for m in snap.data_quality.missing)
    assert snap.data_quality.usable is False
    assert snap.data_quality.status == "failed"
    # And the snapshot is still fully serialisable.
    assert snap.to_json()


@pytest.mark.asyncio
@respx.mock
async def test_explicit_id_survives_a_throttled_resolver() -> None:
    """A caller-supplied id must hold even when every resolver is rate limited."""
    respx.get(f"{DEMO_ROOT}/coins/markets").mock(return_value=httpx.Response(429))
    kit = TickerKit(Config(cache_enabled=False, max_retries=0))
    snap = await kit.get_ticker("BTC", coingecko_id="bitcoin")

    assert snap.identity.coingecko_id == "bitcoin"


@pytest.mark.asyncio
async def test_unresolvable_ticker_is_reported_not_raised() -> None:
    class NoResolver(Provider):
        name = "none"

        supports = frozenset({Capability.RESOLVE})

        async def resolve(self, query: str) -> None:
            return None

    kit = TickerKit(Config(cache_enabled=False), providers=(NoResolver,))
    snap = await kit.get_ticker("MADEUPCOIN")

    assert snap.identity.coingecko_id is None
    # A resolver that returned None contributed nothing, so it is not "used".
    assert snap.data_quality.providers_used == ()


class GatedProvider(Provider):
    """A provider that reports itself unavailable, as CoinMarketCap does without a key."""

    name = "gated"
    supports = frozenset({Capability.META, Capability.AGG_MARKET})

    @classmethod
    def available(cls, config: Config) -> tuple[bool, str | None]:
        return False, "no credentials configured"


@pytest.mark.asyncio
async def test_unavailable_provider_is_skipped_with_a_reason() -> None:
    kit = TickerKit(Config(cache_enabled=False), providers=(GatedProvider, HealthyProvider))
    snap = await kit.get_ticker("BTC")

    assert snap.market.price == pytest.approx(81779.0, rel=1e-4)
    assert [(s.provider, s.reason) for s in snap.data_quality.providers_skipped] == [
        ("gated", "no credentials configured")
    ]
    assert "gated" not in snap.data_quality.providers_used


class TestCache:
    @pytest.mark.asyncio
    async def test_round_trip_and_expiry(self) -> None:
        cache = MemoryCache()
        assert await cache.get("k") is None
        await cache.set("k", {"v": 1}, ttl=60)
        assert await cache.get("k") == {"v": 1}
        await cache.set("expired", 1, ttl=-1)
        assert await cache.get("expired") is None
        await cache.clear()
        assert await cache.get("k") is None

    @pytest.mark.asyncio
    async def test_null_cache_never_stores(self) -> None:
        cache = NullCache()
        await cache.set("k", 1, 60)
        assert await cache.get("k") is None

    def test_disabled_cache_wins_over_configured_path(self, tmp_path) -> None:
        path = tmp_path / "cache.sqlite3"
        kit = TickerKit(Config(cache_enabled=False, cache_path=path))
        assert isinstance(kit.cache, NullCache)
        assert not path.exists()


class TestRetryPolicy:
    @pytest.mark.asyncio
    @respx.mock
    async def test_retries_429_then_succeeds(self) -> None:
        route = respx.get("https://example.test/x")
        route.side_effect = [
            httpx.Response(429),
            httpx.Response(503),
            httpx.Response(200, json={"ok": True}),
        ]
        config = Config(max_retries=3, retry_base_delay=0.001, cache_enabled=False)
        async with HttpClient(config=config) as http:
            data = await http.get_json("https://example.test/x")
        assert data == {"ok": True}
        assert route.call_count == 3

    @pytest.mark.asyncio
    @respx.mock
    async def test_does_not_retry_404(self) -> None:
        """A 404 is a caller/credential problem; retrying it only burns quota."""
        route = respx.get("https://example.test/x").mock(return_value=httpx.Response(404))
        config = Config(max_retries=3, retry_base_delay=0.001, cache_enabled=False)
        async with HttpClient(config=config) as http:
            with pytest.raises(httpx.HTTPStatusError):
                await http.get_json("https://example.test/x")
        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_does_not_retry_401(self) -> None:
        route = respx.get("https://example.test/x").mock(return_value=httpx.Response(401))
        config = Config(max_retries=3, retry_base_delay=0.001, cache_enabled=False)
        async with HttpClient(config=config) as http:
            with pytest.raises(httpx.HTTPStatusError):
                await http.get_json("https://example.test/x")
        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_gives_up_after_max_retries(self) -> None:
        route = respx.get("https://example.test/x").mock(return_value=httpx.Response(503))
        config = Config(max_retries=2, retry_base_delay=0.001, cache_enabled=False)
        async with HttpClient(config=config) as http:
            with pytest.raises(httpx.HTTPStatusError):
                await http.get_json("https://example.test/x")
        assert route.call_count == 3  # initial + 2 retries

    @pytest.mark.asyncio
    @respx.mock
    async def test_retries_timeouts(self) -> None:
        route = respx.get("https://example.test/x")
        route.side_effect = [httpx.ReadTimeout("slow"), httpx.Response(200, json=1)]
        config = Config(max_retries=2, retry_base_delay=0.001, cache_enabled=False)
        async with HttpClient(config=config) as http:
            assert await http.get_json("https://example.test/x") == 1


class TestRateLimiter:
    def test_rejects_non_positive_rpm(self) -> None:
        with pytest.raises(ValueError):
            RateLimiter(0)

    @pytest.mark.asyncio
    async def test_serialises_slots(self) -> None:
        import time

        limiter = RateLimiter(600, name="t")  # 10 slots/second -> 100ms apart
        start = time.monotonic()
        for _ in range(3):
            await limiter.acquire()
        # Three acquisitions must take at least two intervals.
        assert time.monotonic() - start >= 0.15


def test_retry_delay_is_jittered_and_capped() -> None:
    import random

    policy = RetryPolicy(max_retries=5, base_delay=0.5, max_delay=2.0)
    rng = random.Random(0)
    for attempt in range(5):
        ceiling = min(2.0, 0.5 * (2**attempt))
        for _ in range(20):
            delay = policy.delay_for(attempt, rng=rng)
            assert 0.0 <= delay <= ceiling


@pytest.mark.asyncio
async def test_unidentified_asset_is_explicitly_flagged() -> None:
    """A price with no resolved identity must be labelled, not passed off as resolved.

    Guards the exchange-only path: if the aggregator is unavailable the snapshot still
    carries venue prices, but the identity gap has to be stated explicitly.
    """

    class NoResolverNoId(Provider):
        name = "venue-only"
        supports = frozenset({Capability.VENUE_TICKER})

        async def fetch_venue_tickers(self, asset: Any) -> tuple[VenueTicker, ...]:
            return (
                VenueTicker(exchange="stub", symbol="BTC/USD", quote_currency="USD",
                            bid=100.0, ask=100.1, timestamp=utcnow()),
            )

    kit = TickerKit(Config(cache_enabled=False), providers=(NoResolverNoId,))
    snap = await kit.get_ticker("SOMETHING")

    assert snap.market.price is not None          # a price is still available
    assert snap.identity.coingecko_id is None     # but the asset was never identified
    flagged = [m for m in snap.data_quality.missing if m.field == "identity.coingecko_id"]
    assert len(flagged) == 1
    assert "different asset" in flagged[0].reason
    # The price is usable, but the identity gap must not read as a clean result.
    assert snap.data_quality.usable is True
    assert snap.data_quality.status == "degraded"


@pytest.mark.asyncio
async def test_flag_is_not_duplicated_when_the_provider_already_explained_it() -> None:
    class Explaining(Provider):
        name = "explaining"
        supports = frozenset({Capability.RESOLVE})

        async def resolve(self, query: str) -> None:
            return None

    kit = TickerKit(Config(cache_enabled=False), providers=(Explaining,))
    snap = await kit.get_ticker("MYSTERY")

    flagged = [m for m in snap.data_quality.missing if m.field == "identity.coingecko_id"]
    assert len(flagged) == 1


@pytest.mark.asyncio
async def test_resolution_failure_is_recorded() -> None:
    """Regression: a resolver that raises must surface in data_quality.errors.

    Resolution failures were written into each provider's context but read back from a
    local list that nothing appended to, so a rate-limited aggregator produced a
    snapshot with an unidentified asset, a real venue price and zero recorded errors.
    """

    class FailingResolver(Provider):
        name = "failing-resolver"
        supports = frozenset({Capability.RESOLVE, Capability.VENUE_TICKER})

        async def resolve(self, query: str) -> None:
            raise RuntimeError("aggregator rate limited")

        async def fetch_venue_tickers(self, asset: Any) -> tuple[VenueTicker, ...]:
            return (
                VenueTicker(exchange="stub", symbol="BTC/USD", quote_currency="USD",
                            bid=100.0, ask=100.1, timestamp=utcnow()),
            )

    kit = TickerKit(Config(cache_enabled=False), providers=(FailingResolver,))
    snap = await kit.get_ticker("BTC")

    assert snap.identity.coingecko_id is None
    # Exactly one resolve error: the provider's own, not a redundant synthetic one.
    resolve_errors = [e for e in snap.data_quality.errors if e.capability.value == "resolve"]
    assert len(resolve_errors) == 1
    assert resolve_errors[0].provider == "failing-resolver"
    assert resolve_errors[0].exception_type == "RuntimeError"
    assert "rate limited" in resolve_errors[0].message
    # The venue price still came through, and the identity gap is explained.
    assert snap.market.price is not None
    assert any(m.field == "identity.coingecko_id" for m in snap.data_quality.missing)


@pytest.mark.asyncio
async def test_resolution_errors_are_not_double_counted() -> None:
    class FailingResolver(Provider):
        name = "failing-resolver"
        supports = frozenset({Capability.RESOLVE})

        async def resolve(self, query: str) -> None:
            raise RuntimeError("boom")

    kit = TickerKit(Config(cache_enabled=False), providers=(FailingResolver,))
    snap = await kit.get_ticker("BTC")

    pairs = [(e.provider, e.capability, e.message) for e in snap.data_quality.errors]
    assert len(pairs) == len(set(pairs))


class PrimaryAggregator(Provider):
    name = "primary"
    supports = frozenset({Capability.RESOLVE, Capability.AGG_MARKET})

    async def resolve(self, query: str) -> Any:
        from tickerkit.resolve import ResolvedAsset

        return ResolvedAsset(query=query, symbol=query.upper(), coingecko_id="bitcoin")

    async def fetch_market(self, asset: Any) -> Market:
        return Market(
            quote_currency="USD",
            aggregated_price=100.0,
            market_cap=1000.0,
            provenance={
                "aggregated": Provenance(
                    source="primary:/markets",
                    capability=Capability.AGG_MARKET,
                    fetched_at=utcnow(),
                )
            },
        )


class SecondaryAggregator(Provider):
    name = "secondary"
    supports = frozenset({Capability.AGG_MARKET})

    async def fetch_market(self, asset: Any) -> Market:
        return Market(
            quote_currency="USD",
            aggregated_price=102.0,
            fdv=5000.0,
            max_supply=42.0,
            provenance={
                "secondary": Provenance(
                    source="secondary:/markets",
                    capability=Capability.AGG_MARKET,
                    fetched_at=utcnow(),
                )
            },
        )


@pytest.mark.asyncio
async def test_aggregator_markets_are_merged_field_by_field() -> None:
    """A field only the second source has must survive, with per-field provenance."""
    kit = TickerKit(
        Config(cache_enabled=False),
        providers=(PrimaryAggregator, SecondaryAggregator),
    )
    snap = await kit.get_ticker("BTC")

    # Primary wins where both publish a value.
    assert snap.market.aggregated_price == pytest.approx(100.0)
    assert snap.market.market_cap == pytest.approx(1000.0)
    # Gaps are filled from the secondary source rather than dropped.
    assert snap.market.fdv == pytest.approx(5000.0)
    assert snap.market.max_supply == pytest.approx(42.0)
    assert snap.market.provenance["market:fdv"].source == "secondary:/markets"
    assert snap.market.provenance["market:market_cap"].source == "primary:/markets"

    # A 2% aggregator disagreement is recorded at the default 1% threshold.
    discrepancy = next(
        d for d in snap.data_quality.discrepancies
        if d.kind == "aggregator_disagreement"
    )
    assert discrepancy.deviation_pct == pytest.approx(2.0)
    # Both providers contributed, so both are used.
    assert set(snap.data_quality.providers_used) == {"primary", "secondary"}


def test_market_coherence_flags_a_field_block_split_across_sources() -> None:
    from tickerkit.core import _market_coherence_discrepancies

    cg = Provenance(source="coingecko", capability=Capability.AGG_MARKET, fetched_at=utcnow())
    cp = Provenance(source="coinpaprika", capability=Capability.AGG_MARKET, fetched_at=utcnow())

    out = _market_coherence_discrepancies(
        {"market:change_24h": cg, "market:change_24h_pct": cp}
    )

    assert len(out) == 1
    assert out[0].kind == "market_field_source_mismatch"
    assert "coingecko" in out[0].left_source and "coinpaprika" in out[0].left_source


def test_market_coherence_is_silent_for_a_coherent_block() -> None:
    from tickerkit.core import _market_coherence_discrepancies

    cg = Provenance(source="coingecko", capability=Capability.AGG_MARKET, fetched_at=utcnow())
    assert _market_coherence_discrepancies(
        {"market:ath": cg, "market:ath_date": cg, "market:ath_change_pct": cg}
    ) == ()


@pytest.mark.asyncio
async def test_empty_history_is_failed_not_ok() -> None:
    """Regression: a provider returning zero candles must not read as a clean result.

    A history series can be non-empty in the list and still carry no candles (a window
    the source cannot serve). That used to bypass the ``if not series`` safety net, so a
    candleless result reported ``status: "ok"`` / ``usable: true``.
    """
    from tickerkit.history import build_coverage
    from tickerkit.models import HistoryRequest, HistorySeries

    class EmptyHistory(Provider):
        name = "empty-history"
        supports = frozenset({Capability.RESOLVE, Capability.HISTORY})

        async def resolve(self, query: str) -> Any:
            from tickerkit.resolve import ResolvedAsset

            return ResolvedAsset(query=query, symbol=query.upper(), coingecko_id="bitcoin")

        async def fetch_history(
            self, asset: Any, request: HistoryRequest
        ) -> tuple[HistorySeries, ...]:
            return (
                HistorySeries(
                    source="empty-history",
                    symbol="BTC",
                    timeframe=request.timeframe,
                    quote_currency="USD",
                    candles=(),
                    coverage=build_coverage([], request),
                ),
            )

    kit = TickerKit(Config(cache_enabled=False), providers=(EmptyHistory,))
    result = await kit.get_history("BTC", timeframe="1d")

    assert result.consensus is None
    assert result.data_quality.usable is False
    assert result.data_quality.status == "failed"
    assert any(m.field == "history" for m in result.data_quality.missing)


@pytest.mark.asyncio
async def test_history_with_no_usable_candle_is_failed_not_ok() -> None:
    """A series full of invalid candles is no usable history, not a clean result."""
    from datetime import UTC, datetime

    from tickerkit.history import build_coverage
    from tickerkit.models import HistoryCandle, HistoryRequest, HistorySeries

    class InvalidHistory(Provider):
        name = "invalid-history"
        supports = frozenset({Capability.RESOLVE, Capability.HISTORY})

        async def resolve(self, query: str) -> Any:
            from tickerkit.resolve import ResolvedAsset

            return ResolvedAsset(query=query, symbol=query.upper(), coingecko_id="bitcoin")

        async def fetch_history(
            self, asset: Any, request: HistoryRequest
        ) -> tuple[HistorySeries, ...]:
            candles = (
                HistoryCandle(
                    timestamp=datetime(2024, 1, 1, tzinfo=UTC),
                    close=0.0,
                    open=0.0,
                    high=0.0,
                    low=0.0,
                    volume=1.0,
                ),
            )
            return (
                HistorySeries(
                    source="invalid-history",
                    symbol="BTC",
                    timeframe=request.timeframe,
                    quote_currency="USD",
                    candles=candles,
                    coverage=build_coverage([c.timestamp for c in candles], request),
                ),
            )

    kit = TickerKit(Config(cache_enabled=False), providers=(InvalidHistory,))
    result = await kit.get_history("BTC", timeframe="1d")

    assert result.consensus is None
    assert result.data_quality.usable is False
    assert result.data_quality.status == "failed"
    assert any(m.field == "history" for m in result.data_quality.missing)
    assert any(
        d.kind == "history_invalid_candle" for d in result.data_quality.discrepancies
    )


@pytest.mark.asyncio
async def test_incomplete_history_window_degrades_the_result() -> None:
    """A bounded window the source only partly covers is degraded, not clean."""
    from datetime import UTC, datetime, timedelta

    from tickerkit.history import build_coverage
    from tickerkit.models import HistoryCandle, HistoryRequest, HistorySeries

    class PartialHistory(Provider):
        name = "partial-history"
        supports = frozenset({Capability.RESOLVE, Capability.HISTORY})

        async def resolve(self, query: str) -> Any:
            from tickerkit.resolve import ResolvedAsset

            return ResolvedAsset(query=query, symbol=query.upper(), coingecko_id="bitcoin")

        async def fetch_history(
            self, asset: Any, request: HistoryRequest
        ) -> tuple[HistorySeries, ...]:
            # Only the last two days of a ten-day request.
            end = request.end
            assert end is not None
            candles = tuple(
                HistoryCandle(
                    timestamp=end - timedelta(days=offset),
                    close=100.0 + offset,
                    open=100.0 + offset,
                    high=100.0 + offset,
                    low=100.0 + offset,
                    volume=1.0,
                )
                for offset in (1, 0)
            )
            return (
                HistorySeries(
                    source="partial-history",
                    symbol="BTC",
                    timeframe=request.timeframe,
                    quote_currency="USD",
                    kind="ohlcv",
                    candles=candles,
                    coverage=build_coverage(
                        [c.timestamp for c in candles], request, truncated=True
                    ),
                ),
            )

    end = datetime(2024, 1, 10, tzinfo=UTC)
    kit = TickerKit(Config(cache_enabled=False), providers=(PartialHistory,))
    result = await kit.get_history(
        "BTC", timeframe="1d", start=end - timedelta(days=10), end=end
    )

    assert result.data_quality.usable is True
    assert result.data_quality.status == "degraded"
    assert any(m.field == "history.coverage" for m in result.data_quality.missing)


@pytest.mark.asyncio
async def test_identical_failures_across_capabilities_are_deduped() -> None:
    """One venue outage reported by three endpoints is one incident, not three."""

    class NoDataVenue(Provider):
        name = "no-data-venue"
        supports = frozenset(
            {Capability.RESOLVE, Capability.VENUE_TICKER, Capability.ORDERBOOK,
             Capability.TRADES}
        )

        async def resolve(self, query: str) -> Any:
            from tickerkit.resolve import ResolvedAsset

            return ResolvedAsset(query=query, symbol=query.upper(), coingecko_id="bitcoin")

        async def fetch_venue_tickers(self, asset: Any) -> tuple[Any, ...]:
            raise RuntimeError("venue answered: no data for BTC/USD")

        async def fetch_orderbooks(self, asset: Any) -> tuple[Any, ...]:
            raise RuntimeError("venue answered: no data for BTC/USD")

        async def fetch_trades(self, asset: Any) -> tuple[Any, ...]:
            raise RuntimeError("venue answered: no data for BTC/USD")

    kit = TickerKit(Config(cache_enabled=False), providers=(NoDataVenue,))
    snap = await kit.get_ticker("BTC")

    matching = [e for e in snap.data_quality.errors if e.provider == "no-data-venue"]
    assert len(matching) == 1
    assert set(matching[0].capabilities) == {
        Capability.VENUE_TICKER,
        Capability.ORDERBOOK,
        Capability.TRADES,
    }
    assert matching[0].kind == "no_data"


def test_classify_error_distinguishes_unsupported_from_broken() -> None:
    from tickerkit.errors import UnsupportedCapability
    from tickerkit.providers.base import classify_error

    assert classify_error(UnsupportedCapability("no fetchTicker")) == "unsupported"
    assert classify_error(RuntimeError("kraken: EGeneral:No data")) == "no_data"
    assert classify_error(TimeoutError("gateway timeout")) == "error"
