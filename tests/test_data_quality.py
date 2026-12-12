"""Data-quality invariants.

Every test here starts from a malformed provider response and asserts that the library
does one of two things: drops the value and records why, or refuses to let it set the
consensus. A malformed value must never travel through as clean data.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from tickerkit.config import Config
from tickerkit.history import build_history_consensus
from tickerkit.models import (
    Candle,
    DataQuality,
    HistoryCandle,
    HistoryRequest,
    HistorySeries,
    Identity,
    Market,
    TickerSnapshot,
    VenueTicker,
    utcnow,
)
from tickerkit.normalise import bar_issues, dedupe_sorted_candles
from tickerkit.providers.ccxt_provider import _candles_from_rows
from tickerkit.reconcile import (
    _age_text,
    _venue_price,
    apply_consensus,
    build_consensus,
)


def venue(
    exchange: str,
    bid: float | None,
    ask: float | None,
    *,
    last: float | None = None,
    age_seconds: float | None = 0.0,
    timestamp: datetime | None = None,
) -> VenueTicker:
    resolved = timestamp
    if resolved is None and age_seconds is not None:
        resolved = utcnow() - timedelta(seconds=age_seconds)
    return VenueTicker(
        exchange=exchange,
        symbol="BTC/USD",
        quote_currency="USD",
        bid=bid,
        ask=ask,
        last=last,
        timestamp=resolved,
    )


def snapshot_with(venues: tuple[VenueTicker, ...]) -> TickerSnapshot:
    return TickerSnapshot(
        identity=Identity(symbol="BTC"),
        market=Market(quote_currency="USD"),
        data_quality=DataQuality(),
        venues=venues,
    )


class TestMidValidity:
    def test_normal_quote_has_mid(self) -> None:
        assert venue("a", 100.0, 101.0).mid == pytest.approx(100.5)

    def test_locked_quote_is_still_valid(self) -> None:
        assert venue("a", 100.0, 100.0).mid == pytest.approx(100.0)

    def test_crossed_quote_has_no_mid(self) -> None:
        assert venue("a", 101.0, 100.0).mid is None

    def test_non_positive_quote_has_no_mid(self) -> None:
        assert venue("a", 0.0, 0.0).mid is None
        assert venue("a", -5.0, -4.0).mid is None

    def test_one_sided_quote_has_no_mid(self) -> None:
        assert venue("a", 100.0, None).mid is None
        assert venue("a", None, 101.0).mid is None


class TestVenuePriceFallback:
    def test_crossed_quote_falls_back_to_last(self) -> None:
        assert _venue_price(venue("a", 101.0, 100.0, last=99.0)) == pytest.approx(99.0)

    def test_crossed_quote_without_last_is_unusable(self) -> None:
        assert _venue_price(venue("a", 101.0, 100.0)) is None

    def test_one_sided_quote_is_still_usable(self) -> None:
        assert _venue_price(venue("a", None, 101.0)) == pytest.approx(101.0)
        assert _venue_price(venue("a", 99.0, None)) == pytest.approx(99.0)

    def test_zero_and_negative_are_not_prices(self) -> None:
        assert _venue_price(venue("a", 0.0, 0.0)) is None
        assert _venue_price(venue("a", -5.0, -4.0)) is None


class TestCrossedQuoteIsRecorded:
    def test_crossed_venue_is_flagged_and_degrades_status(self) -> None:
        venues = (
            venue("rogue", 101.0, 100.0),
            venue("ok", 100.0, 100.2),
        )
        out = apply_consensus(snapshot_with(venues), Config(), utcnow())
        rogue = next(v for v in out.venues if v.exchange == "rogue")

        assert rogue.quote_invalid is True
        assert rogue.mid is None
        assert any(d.kind == "crossed_quote" for d in out.data_quality.discrepancies)
        assert out.data_quality.status == "degraded"
        # The unusable quote must not contribute a midpoint to the median.
        assert out.market.consensus_price == pytest.approx(100.1, rel=1e-6)

    def test_crossed_venue_with_last_can_still_contribute_that_price(self) -> None:
        venues = (
            venue("rogue", 101.0, 100.0, last=100.0),
            venue("ok", 100.0, 100.0),
        )
        consensus = build_consensus(venues, Config(), utcnow())
        assert consensus.price == pytest.approx(100.0)


class TestClockSkew:
    def test_future_timestamp_is_not_fresh(self) -> None:
        now = utcnow()
        future = venue("skewed", 100.0, 100.0, timestamp=now + timedelta(hours=3))
        consensus = build_consensus((future,), Config(), now)

        assert consensus.price is None
        assert consensus.clock_skew_excluded == ("skewed",)

    def test_small_skew_within_allowance_is_accepted(self) -> None:
        now = utcnow()
        slightly_ahead = venue("fast", 100.0, 100.0, timestamp=now + timedelta(seconds=5))
        assert build_consensus((slightly_ahead,), Config(), now).price == pytest.approx(100.0)

    def test_skewed_venue_is_marked_and_recorded(self) -> None:
        now = utcnow()
        venues = (
            venue("skewed", 100.0, 100.0, timestamp=now + timedelta(hours=3)),
            venue("ok", 200.0, 200.0, timestamp=now),
        )
        out = apply_consensus(snapshot_with(venues), Config(), now)
        skewed = next(v for v in out.venues if v.exchange == "skewed")

        assert skewed.clock_skew is True
        assert skewed.is_excluded is True
        assert any(d.kind == "clock_skew" for d in out.data_quality.discrepancies)
        assert out.data_quality.status == "degraded"
        assert out.market.consensus_price == pytest.approx(200.0)

    def test_age_text_never_prints_a_negative_age(self) -> None:
        now = utcnow()
        assert "in the future" in _age_text(now + timedelta(hours=3), now)


class TestCandleInvariants:
    def test_valid_bar_has_no_issues(self) -> None:
        assert bar_issues(open=100, high=101, low=99, close=100.5, volume=5) == ()

    def test_close_only_bar_is_allowed(self) -> None:
        assert bar_issues(open=None, high=None, low=None, close=100, volume=None) == ()

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"open": 100, "high": 90, "low": 110, "close": 100, "volume": 1}, "high<low"),
            ({"open": 100, "high": 101, "low": 99, "close": 102, "volume": 1}, "close>high"),
            ({"open": 100, "high": 101, "low": 99, "close": 98, "volume": 1}, "close<low"),
            ({"open": 102, "high": 101, "low": 99, "close": 100, "volume": 1}, "open>high"),
            ({"open": 100, "high": 101, "low": 99, "close": 100, "volume": -1}, "volume<0"),
            ({"open": 100, "high": 101, "low": 99, "close": 0, "volume": 1}, "close<=0"),
        ],
    )
    def test_malformed_bar_is_reported(self, kwargs: dict, expected: str) -> None:
        assert expected in bar_issues(**kwargs)

    def test_dedupe_sorts_and_keeps_the_last_write(self) -> None:
        first = datetime(2024, 1, 1, tzinfo=UTC)
        second = first + timedelta(hours=1)
        candles = [
            Candle(timestamp=second, open=1, high=2, low=0.5, close=2, volume=1),
            Candle(timestamp=first, open=1, high=2, low=0.5, close=1, volume=1),
            Candle(timestamp=first, open=1, high=3, low=0.5, close=3, volume=1),
        ]
        ordered, dropped = dedupe_sorted_candles(candles)
        assert [c.timestamp for c in ordered] == [first, second]
        assert ordered[0].close == 3
        assert dropped == 1

    def test_ccxt_history_rows_drop_invalid_bars(self) -> None:
        ts = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)
        rows = [
            [ts, 100, 101, 99, 100.5, 5],          # valid
            [ts + 1, 100, 90, 110, 100, 5],        # high < low
            [ts + 2, 100, 101, 99, 0, 5],          # zero close
            [ts + 3, 100],                          # too short
        ]
        candles, dropped = _candles_from_rows(rows)
        assert len(candles) == 1
        assert dropped == 3


def _history_series(
    source: str, closes: list[float], start: datetime, timeframe: str = "1d"
) -> HistorySeries:
    candles = tuple(
        HistoryCandle(
            timestamp=start + timedelta(days=index),
            close=close,
            open=close,
            high=close,
            low=close,
            volume=1.0,
        )
        for index, close in enumerate(closes)
    )
    return HistorySeries(
        source=source,
        symbol="BTC",
        timeframe=timeframe,
        quote_currency="USD",
        kind="ohlcv",
        candles=candles,
    )


class TestHistoryNonPositiveCloses:
    def test_zero_close_source_cannot_halve_the_consensus(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        request = HistoryRequest(timeframe="1d", start=start, end=start)
        good = _history_series("ccxt:binance", [100.0, 100.0], start)
        zeros = _history_series("ccxt:kraken", [0.0, 0.0], start)

        consensus, discrepancies = build_history_consensus(
            [good, zeros], Config(), request
        )

        assert consensus is not None
        assert [c.close for c in consensus.candles] == pytest.approx([100.0, 100.0])
        assert consensus.inputs == ("ccxt:binance",)
        assert consensus.low_confidence is True
        assert any(d.kind == "history_invalid_candle" for d in discrepancies)

    def test_partially_invalid_source_keeps_its_valid_points(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        request = HistoryRequest(timeframe="1d", start=start, end=start + timedelta(days=1))
        good = _history_series("ccxt:binance", [100.0, 100.0], start)
        mixed = _history_series("ccxt:kraken", [100.0, 0.0], start)

        consensus, discrepancies = build_history_consensus(
            [good, mixed], Config(), request
        )

        assert consensus is not None
        assert [c.close for c in consensus.candles] == pytest.approx([100.0, 100.0])
        assert any(d.kind == "history_invalid_candle" for d in discrepancies)

    def test_all_invalid_sources_yield_no_consensus(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        request = HistoryRequest(timeframe="1d", start=start, end=start)
        zeros = _history_series("ccxt:kraken", [0.0, -1.0], start)

        consensus, discrepancies = build_history_consensus([zeros], Config(), request)
        assert consensus is None
        # The drop is still recorded even when no usable source remains.
        assert [d.kind for d in discrepancies] == ["history_invalid_candle"]

    def test_every_source_anomalous_is_disputed_not_clean(self) -> None:
        """Two tight clusters leave no defensible trim; the median must not read clean."""
        start = datetime(2024, 1, 1, tzinfo=UTC)
        request = HistoryRequest(timeframe="1d", start=start, end=start)
        series = [
            _history_series("a", [100.0], start),
            _history_series("b", [100.0], start),
            _history_series("c", [200.0], start),
            _history_series("d", [200.0], start),
        ]

        consensus, discrepancies = build_history_consensus(series, Config(), request)

        assert consensus is not None
        assert consensus.method == "median_disputed"
        assert consensus.low_confidence is True
        assert consensus.candles[0].close == pytest.approx(150.0)
        assert any(
            d.kind == "history_consensus_low_confidence" for d in discrepancies
        )


def test_non_positive_aggregator_price_is_not_a_price() -> None:
    """A 0/negative aggregator price is missing data, not a usable price."""
    from tickerkit.core import _merge_markets

    market = Market(quote_currency="USD", aggregated_price=0.0, market_cap=123.0)

    merged, provenance = _merge_markets([market], "USD", {})

    assert merged.aggregated_price is None
    assert merged.market_cap == pytest.approx(123.0)
    assert "market:aggregated_price" not in provenance
