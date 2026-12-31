"""History adapters and the deep-pagination walk, replayed from recorded fixtures.

No network is touched: CoinGecko and DefiLlama answer through ``respx``; ccxt's pager is
driven by a fake exchange so the walk itself is tested rather than a live venue.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import ClassVar

import httpx
import pytest
import respx

from tickerkit.cache import MemoryCache
from tickerkit.capabilities import Capability
from tickerkit.config import Config
from tickerkit.history import build_coverage
from tickerkit.http import HttpClient
from tickerkit.models import (
    HistoryAssetMetadata,
    HistoryCandle,
    HistoryRequest,
    HistoryResult,
    HistorySeries,
    MarketCapPoint,
)
from tickerkit.providers.base import Provider, ProviderContext, provenance_for
from tickerkit.providers.ccxt_provider import (
    CcxtProvider,
    _candles_from_rows,
    _exchange_max_limit,
    _ohlcv_fetcher,
    _paginate_ohlcv,
)
from tickerkit.providers.coingecko import DEMO_ROOT, PRO_ROOT, CoinGeckoProvider
from tickerkit.providers.defillama import COINS_BASE_URL, DefiLlamaProvider
from tickerkit.resolve import ResolvedAsset

from ..conftest import load_fixture

DAY_MS = 86_400_000
START_MS = 1_704_067_200_000  # 2024-01-01T00:00:00Z


def _context(config: Config | None = None) -> tuple[Config, HttpClient, ProviderContext]:
    config = config or Config(cache_enabled=False, max_retries=0)
    http = HttpClient(config=config)
    return config, http, ProviderContext(config=config, http=http, cache=MemoryCache())


def _request(
    *,
    timeframe: str = "1d",
    start: datetime | None = None,
    end: datetime | None = None,
) -> HistoryRequest:
    return HistoryRequest(timeframe=timeframe, start=start, end=end)


# --------------------------------------------------------------------------- coingecko


class TestCoinGeckoHistory:
    @pytest.mark.asyncio
    @respx.mock
    async def test_parses_close_only_series_and_marks_it_price_kind(self) -> None:
        # A Pro key is used because the recorded window (Jan 2024) is older than the
        # keyless 365-day limit; the keyless clamp is exercised in the next test.
        respx.get(f"{PRO_ROOT}/coins/bitcoin/market_chart/range").mock(
            return_value=httpx.Response(
                200, json=load_fixture("coingecko_market_chart_range.json")
            )
        )
        _config, http, ctx = _context(Config(cache_enabled=False, max_retries=0, coingecko_pro_api_key="k"))
        provider = CoinGeckoProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")
        request = _request(
            start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 5, tzinfo=UTC)
        )

        series = await provider.fetch_history(asset, request)

        assert len(series) == 1
        result = series[0]
        assert result.kind == "price"
        assert len(result.candles) == 5
        # Close-only: OHLC is never invented from the single price.
        assert result.candles[0].open is None
        assert result.candles[0].close == 42000.0
        assert result.coverage is not None and result.coverage.complete is True
        assert ctx.provenance["history:coingecko:1d"].capability is Capability.HISTORY
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_public_api_window_is_clamped_and_reported(self) -> None:
        """A pre-365-day request is clamped, not failed, and says it was truncated."""
        route = respx.get(f"{DEMO_ROOT}/coins/bitcoin/market_chart/range").mock(
            return_value=httpx.Response(
                200, json=load_fixture("coingecko_market_chart_range.json")
            )
        )
        _config, http, ctx = _context()
        provider = CoinGeckoProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")
        request = _request(start=datetime(2017, 1, 1, tzinfo=UTC))

        series = await provider.fetch_history(asset, request)

        coverage = series[0].coverage
        assert coverage is not None
        assert coverage.truncated is True
        assert coverage.complete is False
        assert coverage.note is not None and "365 days" in coverage.note
        # The clamp is real: the outgoing `from` is not the requested 2017 start.
        assert "from=1483228800" not in str(route.calls[0].request.url)
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_history_metadata_exposes_point_in_time_market_cap(self) -> None:
        route = respx.get(f"{PRO_ROOT}/coins/bitcoin/market_chart/range").mock(
            return_value=httpx.Response(
                200, json=load_fixture("coingecko_market_chart_range.json")
            )
        )
        _config, http, ctx = _context(
            Config(cache_enabled=False, max_retries=0, coingecko_pro_api_key="k")
        )
        provider = CoinGeckoProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")
        request = _request(
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 5, tzinfo=UTC),
        )

        series = await provider.fetch_history(asset, request)
        metadata = await provider.fetch_history_metadata(asset, request)

        assert len(series) == 1
        assert metadata is not None
        assert metadata.market_cap == 870_000_000_000.0
        assert metadata.as_of == datetime(2024, 1, 5, tzinfo=UTC)
        assert [p.market_cap for p in metadata.market_cap_series] == [
            820e9,
            840e9,
            830e9,
            860e9,
            870e9,
        ]
        assert metadata.fdv is None
        assert metadata.provenance is not None
        assert metadata.provenance.capability is Capability.HISTORY
        # Metadata reuses the price response instead of spending a second upstream call.
        assert route.call_count == 1
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_history_metadata_left_none_when_market_caps_absent(self) -> None:
        respx.get(f"{PRO_ROOT}/coins/bitcoin/market_chart/range").mock(
            return_value=httpx.Response(200, json={"prices": [[START_MS, 42000.0]]})
        )
        _config, http, ctx = _context(
            Config(cache_enabled=False, max_retries=0, coingecko_pro_api_key="k")
        )
        provider = CoinGeckoProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")
        request = _request(
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 2, tzinfo=UTC),
        )

        metadata = await provider.fetch_history_metadata(asset, request)

        assert metadata is not None
        assert metadata.market_cap is None
        assert metadata.as_of is None
        assert metadata.market_cap_series == ()
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_error_envelope_shape_is_rejected(self) -> None:
        """``{"error": {"status": ...}}`` must raise, not flow into the price reader."""
        from tickerkit.errors import ProviderError

        respx.get(f"{DEMO_ROOT}/coins/bitcoin/market_chart/range").mock(
            return_value=httpx.Response(
                200,
                json={
                    "error": {
                        "status": {
                            "error_code": 10012,
                            "error_message": "Your request exceeds the allowed time range.",
                        }
                    }
                },
            )
        )
        _config, http, ctx = _context()
        provider = CoinGeckoProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")

        with pytest.raises(ProviderError) as excinfo:
            await provider.fetch_history(asset, _request())
        assert "10012" in str(excinfo.value)
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_positive_price_points_are_dropped(self) -> None:
        respx.get(f"{PRO_ROOT}/coins/bitcoin/market_chart/range").mock(
            return_value=httpx.Response(
                200,
                json={
                    "prices": [
                        [START_MS, 0.0],
                        [START_MS + DAY_MS, 42000.0],
                        [START_MS + 2 * DAY_MS, -1.0],
                    ]
                },
            )
        )
        _config, http, ctx = _context(
            Config(cache_enabled=False, max_retries=0, coingecko_pro_api_key="k")
        )
        provider = CoinGeckoProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")
        request = _request(
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 4, tzinfo=UTC),
        )

        series = await provider.fetch_history(asset, request)

        assert [c.close for c in series[0].candles] == [42000.0]
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_unresolved_asset_yields_nothing(self) -> None:
        _config, http, ctx = _context()
        provider = CoinGeckoProvider(ctx)
        assert await provider.fetch_history(ResolvedAsset(query="X", symbol="X"), _request()) == ()
        await http.aclose()


# --------------------------------------------------------------------------- defillama


class TestDefiLlamaHistory:
    @pytest.mark.asyncio
    @respx.mock
    async def test_parses_chart_points_using_the_gecko_join_key(self) -> None:
        route = respx.get(url__startswith=f"{COINS_BASE_URL}/chart/").mock(
            return_value=httpx.Response(200, json=load_fixture("defillama_chart_btc.json"))
        )
        _config, http, ctx = _context()
        provider = DefiLlamaProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")

        series = await provider.fetch_history(asset, _request())

        assert len(series) == 1
        assert series[0].kind == "price"
        assert [c.close for c in series[0].candles] == [42000.0, 43000.0, 42500.0]
        # The join key is the CoinGecko id, encoded literally.
        assert "coingecko:bitcoin" in str(route.calls[0].request.url)
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_sub_hourly_timeframe_is_declined_with_a_reason(self) -> None:
        _config, http, ctx = _context()
        provider = DefiLlamaProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")

        series = await provider.fetch_history(asset, _request(timeframe="5m"))

        assert series == ()
        assert any("history.5m" in m.field for m in ctx.missing)
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_unresolved_asset_is_never_guessed(self) -> None:
        _config, http, ctx = _context()
        provider = DefiLlamaProvider(ctx)
        assert await provider.fetch_history(ResolvedAsset(query="BTC", symbol="BTC"), _request()) == ()
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_empty_coins_object_is_missing_not_zero(self) -> None:
        respx.get(url__startswith=f"{COINS_BASE_URL}/chart/").mock(
            return_value=httpx.Response(200, json={"coins": {}})
        )
        _config, http, ctx = _context()
        provider = DefiLlamaProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")

        assert await provider.fetch_history(asset, _request()) == ()
        assert any("history.1d" in m.field for m in ctx.missing)
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_positive_price_points_are_dropped(self) -> None:
        respx.get(url__startswith=f"{COINS_BASE_URL}/chart/").mock(
            return_value=httpx.Response(
                200,
                json={
                    "coins": {
                        "coingecko:bitcoin": {
                            "prices": [
                                {"timestamp": 1704067200, "price": 0.0},
                                {"timestamp": 1704153600, "price": 42000.0},
                                {"timestamp": 1704240000, "price": -1.0},
                            ]
                        }
                    }
                },
            )
        )
        _config, http, ctx = _context()
        provider = DefiLlamaProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")

        series = await provider.fetch_history(asset, _request())

        assert [c.close for c in series[0].candles] == [42000.0]
        await http.aclose()

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_finite_point_timestamps_are_dropped_not_fatal(self) -> None:
        respx.get(url__startswith=f"{COINS_BASE_URL}/chart/").mock(
            return_value=httpx.Response(
                200,
                text=(
                    '{"coins":{"coingecko:bitcoin":{"prices":['
                    '{"timestamp":NaN,"price":42000.0},'
                    '{"timestamp":1704153600,"price":43000.0},'
                    '{"timestamp":Infinity,"price":44000.0}]}}}'
                ),
            )
        )
        _config, http, ctx = _context()
        provider = DefiLlamaProvider(ctx)
        asset = ResolvedAsset(query="BTC", symbol="BTC", coingecko_id="bitcoin")

        series = await provider.fetch_history(asset, _request())

        assert [c.close for c in series[0].candles] == [43000.0]
        await http.aclose()


# --------------------------------------------------------------------------- ccxt pager


class _FakeExchange:
    """Serves a fixed candle list, slicing by ``since`` like a real venue."""

    def __init__(self, rows: list[list[float]], *, ignore_since: bool = False) -> None:
        self.rows = rows
        self.ignore_since = ignore_since
        self.calls: list[int | None] = []

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, since: int | None = None, limit: int | None = None
    ) -> list[list[float]]:
        self.calls.append(since)
        limit = limit or len(self.rows)
        if since is None or self.ignore_since:
            return self.rows[:limit]
        return [row for row in self.rows if row[0] >= since][:limit]


def _rows(count: int) -> list[list[float]]:
    return [
        [START_MS + i * DAY_MS, 100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i, 10.0]
        for i in range(count)
    ]


class TestCcxtPager:
    @pytest.mark.asyncio
    async def test_walks_forward_until_the_window_is_covered(self) -> None:
        exchange = _FakeExchange(_rows(10))
        fetch = _ohlcv_fetcher(exchange, "BTC/USDT", "1d")
        rows, calls, truncated = await _paginate_ohlcv(
            fetch,
            interval_ms=DAY_MS,
            start_ms=START_MS,
            end_ms=START_MS + 9 * DAY_MS,
            page_limit=3,
            max_calls=10,
        )
        assert len(rows) == 10
        assert calls == 4  # three full pages of 3 plus the final 1
        assert truncated is False

    @pytest.mark.asyncio
    async def test_stops_and_flags_truncation_at_the_call_ceiling(self) -> None:
        exchange = _FakeExchange(_rows(10))
        fetch = _ohlcv_fetcher(exchange, "BTC/USDT", "1d")
        rows, calls, truncated = await _paginate_ohlcv(
            fetch,
            interval_ms=DAY_MS,
            start_ms=START_MS,
            end_ms=START_MS + 9 * DAY_MS,
            page_limit=3,
            max_calls=2,
        )
        assert calls == 2
        assert truncated is True
        assert len(rows) == 6

    @pytest.mark.asyncio
    async def test_a_venue_that_ignores_since_cannot_spin(self) -> None:
        """Kraken-style responses would otherwise loop forever re-requesting the top."""
        exchange = _FakeExchange(_rows(5), ignore_since=True)
        fetch = _ohlcv_fetcher(exchange, "BTC/USDT", "1d")
        rows, calls, _ = await _paginate_ohlcv(
            fetch,
            interval_ms=DAY_MS,
            start_ms=START_MS,
            end_ms=START_MS + 100 * DAY_MS,
            page_limit=3,
            max_calls=10,
        )
        assert calls == 2, "must stop as soon as a page adds nothing new"
        assert len(rows) == 3

    @pytest.mark.asyncio
    async def test_empty_page_ends_the_walk(self) -> None:
        exchange = _FakeExchange([])
        fetch = _ohlcv_fetcher(exchange, "BTC/USDT", "1d")
        rows, calls, truncated = await _paginate_ohlcv(
            fetch,
            interval_ms=DAY_MS,
            start_ms=START_MS,
            end_ms=START_MS + DAY_MS,
            page_limit=1000,
            max_calls=10,
        )
        assert rows == [] and calls == 1 and truncated is False

    @pytest.mark.asyncio
    async def test_paginator_skips_malformed_rows_without_aborting(self) -> None:
        async def fetch(since: int | None, limit: int) -> list[object]:
            return [
                None,
                "not-a-row",
                ["not-a-timestamp", 1.0, 2.0, 0.5, 1.5, 10.0],
                [float("nan"), 1.0, 2.0, 0.5, 1.5, 10.0],
                [START_MS + DAY_MS, 1.0, 2.0, 0.5, 1.5, 10.0],
            ]

        rows, calls, truncated = await _paginate_ohlcv(
            fetch,  # type: ignore[arg-type]
            interval_ms=DAY_MS,
            start_ms=START_MS,
            end_ms=START_MS + DAY_MS,
            page_limit=10,
            max_calls=5,
        )

        assert len(rows) == 1 and rows[0][0] == START_MS + DAY_MS
        assert calls == 1 and truncated is False

    def test_row_conversion_drops_malformed_rows(self) -> None:
        rows = [
            [START_MS, 1.0, 2.0, 0.5, 1.5, 10.0],
            [START_MS + DAY_MS, 1.0],  # too short
            [START_MS + 2 * DAY_MS, float("nan"), 2.0, 0.5, 1.5, 10.0],  # non-finite
        ]
        candles, dropped = _candles_from_rows(rows)
        assert len(candles) == 1
        assert dropped == 2
        assert candles[0].close == 1.5 and candles[0].is_ohlcv

    def test_row_conversion_tolerates_non_row_and_non_finite_values(self) -> None:
        rows: list[object] = [
            [START_MS, 1.0, 2.0, 0.5, 1.5, 10.0],
            None,
            ["not-a-timestamp", 1.0, 2.0, 0.5, 1.5, 10.0],
            [float("inf"), 1.0, 2.0, 0.5, 1.5, 10.0],
        ]
        candles, dropped = _candles_from_rows(rows)
        assert len(candles) == 1 and dropped == 3

    def test_row_conversion_reads_optional_quote_volume_and_trade_count(self) -> None:
        rows = [
            [START_MS, 1.0, 2.0, 0.5, 1.5, 10.0, 15.0, 4],
            [
                START_MS + DAY_MS,
                "1.0",
                "2.0",
                "0.5",
                "1.5",
                "10.0",
                START_MS + 2 * DAY_MS - 1,
                "25.0",
                "7",
                "0",
                "0",
                "0",
            ],
            [START_MS + 2 * DAY_MS, 1.0, 2.0, 0.5, 1.5, 10.0],
        ]
        candles, dropped = _candles_from_rows(rows)
        assert dropped == 0
        assert candles[0].quote_volume == 15.0
        assert candles[0].trade_count == 4
        assert candles[1].quote_volume == 25.0
        assert candles[1].trade_count == 7
        assert candles[2].quote_volume is None
        assert candles[2].trade_count is None

    def test_row_conversion_reads_bounded_taker_flow_fields(self) -> None:
        rows = [
            [
                START_MS,
                1.0,
                2.0,
                0.5,
                1.5,
                10.0,
                START_MS + DAY_MS - 1,
                50.0,
                4,
                6.0,
                30.0,
                0,
            ],
            [START_MS + DAY_MS, 1.0, 2.0, 0.5, 1.5, 10.0, 15.0, 4],
        ]
        candles, dropped = _candles_from_rows(rows)
        assert dropped == 0
        raw = candles[0]
        assert raw.taker_buy_volume == 6.0
        assert raw.taker_sell_volume == 4.0
        assert raw.taker_buy_quote_volume == 30.0
        assert raw.taker_sell_quote_volume == 20.0
        extended = candles[1]
        assert extended.taker_buy_volume is None
        assert extended.taker_sell_volume is None
        assert extended.taker_buy_quote_volume is None
        assert extended.taker_sell_quote_volume is None

    def test_row_conversion_drops_taker_buy_above_bar_total(self) -> None:
        rows = [
            [
                START_MS,
                1.0,
                2.0,
                0.5,
                1.5,
                10.0,
                START_MS + DAY_MS - 1,
                50.0,
                4,
                11.0,
                30.0,
                0,
            ],
            [
                START_MS + DAY_MS,
                1.0,
                2.0,
                0.5,
                1.5,
                10.0,
                START_MS + 2 * DAY_MS - 1,
                50.0,
                4,
                6.0,
                51.0,
                0,
            ],
        ]
        candles, dropped = _candles_from_rows(rows)
        assert candles == []
        assert dropped == 2

    @pytest.mark.asyncio
    async def test_binance_history_fetcher_uses_raw_klines_with_extras(self) -> None:
        class _RawBinance:
            id: ClassVar[str] = "binance"
            markets: ClassVar[dict[str, dict[str, str]]] = {
                "BTC/USDT": {"id": "BTCUSDT", "type": "spot"}
            }
            timeframes: ClassVar[dict[str, str]] = {"1d": "1d"}

            def __init__(self) -> None:
                self.params: list[dict[str, object]] = []

            async def publicGetKlines(self, params: dict[str, object]) -> list[list[object]]:
                self.params.append(params)
                return [
                    [
                        START_MS,
                        "100.0",
                        "101.0",
                        "99.0",
                        "100.5",
                        "5.0",
                        START_MS + DAY_MS - 1,
                        "500.0",
                        "12",
                        "0",
                        "0",
                        "0",
                    ]
                ]

        exchange = _RawBinance()
        fetch = _ohlcv_fetcher(exchange, "BTC/USDT", "1d")
        rows = await fetch(START_MS, 10)
        candles, dropped = _candles_from_rows(rows)

        assert exchange.params == [
            {"symbol": "BTCUSDT", "interval": "1d", "limit": 10, "startTime": START_MS}
        ]
        assert dropped == 0
        assert len(candles) == 1
        assert candles[0].quote_volume == 500.0
        assert candles[0].trade_count == 12

    def test_millisecond_values_reject_non_finite_and_overflow(self) -> None:
        from tickerkit.providers.ccxt_helpers import _ms_value

        assert _ms_value(float("nan")) is None
        assert _ms_value(float("inf")) is None
        assert _ms_value("inf") is None
        assert _ms_value(10**1000) is None
        assert _ms_value(START_MS) == START_MS

    def test_max_limit_reads_the_exchange_advertisement(self) -> None:
        class _Ex:
            options: ClassVar[dict[str, object]] = {"fetchOHLCV": {"maxLimit": 300}}

        assert _exchange_max_limit(_Ex()) == 300
        assert _exchange_max_limit(object()) == 1000


# --------------------------------------------------------------------------- orchestration


class _FakeHistoryProvider(Provider):
    name = "fakehist"
    supports = frozenset({Capability.RESOLVE, Capability.HISTORY})

    async def resolve(self, query: str) -> ResolvedAsset | None:
        return ResolvedAsset(
            query=query, symbol="BTC", name="Bitcoin", coingecko_id="bitcoin"
        )

    async def fetch_history(
        self, asset: ResolvedAsset, request: HistoryRequest
    ) -> tuple[HistorySeries, ...]:
        candles = tuple(
            HistoryCandle(
                timestamp=datetime(2024, 1, d, tzinfo=UTC),
                close=float(42000 + d),
                open=float(42000 + d),
                high=float(42000 + d),
                low=float(42000 + d),
                volume=1.0,
            )
            for d in (1, 2, 3)
        )
        return (
            HistorySeries(
                source="fakehist:btc",
                symbol="BTC",
                timeframe=request.timeframe,
                quote_currency="USD",
                kind="ohlcv",
                candles=candles,
                coverage=build_coverage([c.timestamp for c in candles], request, calls=1),
                provenance=provenance_for(
                    source="fakehist:btc",
                    capability=Capability.HISTORY,
                    url="https://fake.test/btc",
                ),
            ),
        )


class TestHistoryOrchestration:
    @pytest.mark.asyncio
    async def test_get_history_resolves_then_fans_out(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(_FakeHistoryProvider,), config=Config(cache_ttl=0))
        result = await kit.get_history("BTC", timeframe="1d")

        assert result.identity.coingecko_id == "bitcoin"
        assert len(result.series) == 1
        assert result.consensus is not None
        assert result.consensus.candles[0].close == 42001.0
        assert "fakehist" in result.data_quality.providers_used
        assert result.data_quality.provenance  # provenance flowed through

    @pytest.mark.asyncio
    async def test_no_provider_explains_the_empty_result(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(), config=Config(cache_ttl=0))
        result = await kit.get_history("BTC", timeframe="1d")

        assert result.series == () and result.consensus is None
        assert any(m.field == "history" for m in result.data_quality.missing)

    @pytest.mark.asyncio
    async def test_incomplete_window_is_surfaced_in_quality(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(_FakeHistoryProvider,), config=Config(cache_ttl=0))
        # The fake only has 2024-01-01..03; asking for a wider window must say so.
        result = await kit.get_history(
            "BTC",
            timeframe="1d",
            start=datetime(2023, 12, 1, tzinfo=UTC),
            end=datetime(2024, 1, 10, tzinfo=UTC),
        )
        assert any(m.field == "history.coverage" for m in result.data_quality.missing)

    @pytest.mark.asyncio
    async def test_bounded_complete_window_is_not_flagged(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(_FakeHistoryProvider,), config=Config(cache_ttl=0))
        result = await kit.get_history(
            "BTC",
            timeframe="1d",
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 3, tzinfo=UTC),
        )
        assert not any(m.field == "history.coverage" for m in result.data_quality.missing)

    @pytest.mark.asyncio
    async def test_history_exposes_asset_metadata_and_venue_coverage(self) -> None:
        from tickerkit.core import TickerKit

        class MetadataProvider(_FakeHistoryProvider):
            name = "fakehistmeta"
            supports = frozenset({Capability.RESOLVE, Capability.HISTORY})

            async def fetch_history_metadata(
                self, asset: ResolvedAsset, request: HistoryRequest
            ) -> HistoryAssetMetadata:
                return HistoryAssetMetadata(
                    quote_currency="USD",
                    as_of=datetime(2024, 1, 3, tzinfo=UTC),
                    market_cap=870_000_000_000.0,
                    market_cap_series=(
                        MarketCapPoint(
                            timestamp=datetime(2024, 1, 3, tzinfo=UTC),
                            market_cap=870_000_000_000.0,
                        ),
                    ),
                    provenance=provenance_for(
                        source="fakehistmeta:btc",
                        capability=Capability.HISTORY,
                        url="https://fake.test/btc/mcap",
                    ),
                )

        from tickerkit.render import history_flat_metrics

        kit = TickerKit(providers=(MetadataProvider,), config=Config(cache_ttl=0))
        result = await kit.get_history("BTC", timeframe="1d")

        assert result.asset_metadata is not None
        assert result.market_cap == 870_000_000_000.0
        assert result.market_metadata is result.asset_metadata
        assert result.fdv is None
        assert [(v.source, v.candles, v.in_consensus) for v in result.venue_coverage] == [
            ("fakehist:btc", 3, True)
        ]
        assert not any(m.field == "history.market_cap" for m in result.data_quality.missing)
        assert any(m.field == "history.fdv" for m in result.data_quality.missing)
        payload = result.to_dict()
        assert payload["asset_metadata"]["market_cap"] == 870_000_000_000.0
        assert payload["venue_coverage"][0]["candles"] == 3
        assert HistoryResult.from_dict(payload).asset_metadata == result.asset_metadata
        row = history_flat_metrics(result)
        assert row["market_cap"] == 870_000_000_000.0
        assert row["venue_coverage"] == "fakehist:btc:3"

    @pytest.mark.asyncio
    async def test_missing_market_metadata_is_explained_not_fabricated(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(_FakeHistoryProvider,), config=Config(cache_ttl=0))
        result = await kit.get_history("BTC", timeframe="1d")

        assert result.asset_metadata is not None
        assert result.asset_metadata.market_cap is None
        assert result.asset_metadata.fdv is None
        missing = {m.field for m in result.data_quality.missing}
        assert {"history.market_cap", "history.fdv"} <= missing


# --------------------------------------------------------------------------- derivatives history


class _FakeDerivativesExchange:
    """Minimal ccxt exchange serving paginated funding-rate and open-interest history."""

    def __init__(
        self,
        funding_rows: list[dict[str, object]],
        oi_rows: list[dict[str, object]],
        *,
        has_funding: bool = True,
        has_oi: bool = True,
        contract_size: float = 2.0,
    ) -> None:
        self.funding_rows = funding_rows
        self.oi_rows = oi_rows
        self.has = {
            "fetchFundingRateHistory": has_funding,
            "fetchOpenInterestHistory": has_oi,
            "swap": True,
            "future": True,
        }
        self.markets = {
            "BTC/USDT:USDT": {
                "base": "BTC",
                "quote": "USDT",
                "type": "swap",
                "active": True,
                "contractSize": contract_size,
            }
        }
        self.options = {
            "fetchFundingRateHistory": {"maxLimit": 2},
            "fetchOpenInterestHistory": {"maxLimit": 2},
        }
        self.urls = {"api": {"public": "https://deriv.example.test"}}
        self.funding_calls: list[int | None] = []
        self.oi_calls: list[int | None] = []

    async def load_markets(self) -> dict[str, dict[str, object]]:
        return self.markets

    async def fetch_funding_rate_history(
        self,
        symbol: str,
        since: int | None = None,
        limit: int | None = None,
        **_: object,
    ) -> list[dict[str, object]]:
        self.funding_calls.append(since)
        rows = self.funding_rows
        if since is not None:
            rows = [row for row in rows if int(row["timestamp"]) >= since]
        return rows[: limit or len(rows)]

    async def fetch_open_interest_history(
        self,
        symbol: str,
        timeframe: str = "1h",
        since: int | None = None,
        limit: int | None = None,
        **_: object,
    ) -> list[dict[str, object]]:
        self.oi_calls.append(since)
        rows = self.oi_rows
        if since is not None:
            rows = [row for row in rows if int(row["timestamp"]) >= since]
        return rows[: limit or len(rows)]


def _deriv_provider(
    exchange: _FakeDerivativesExchange, *, history_max_calls: int = 25
) -> tuple[CcxtProvider, ProviderContext, HttpClient]:
    config = Config(
        exchanges=("stub",),
        perp_exchanges=("stub",),
        cache_enabled=False,
        max_retries=0,
        history_max_calls=history_max_calls,
    )
    http = HttpClient(config=config)
    ctx = ProviderContext(config=config, http=http, cache=MemoryCache())
    provider = CcxtProvider(ctx)
    provider._exchanges["stub"] = exchange  # bypass real ccxt instantiation
    return provider, ctx, http


def _deriv_asset() -> ResolvedAsset:
    from tickerkit.resolve import MarketRef

    return ResolvedAsset(
        query="BTC",
        symbol="BTC",
        derivative_markets=(MarketRef("stub", "BTC/USDT:USDT", "USDT", "swap"),),
    )


def _deriv_rows(days: list[int]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    funding = [
        {
            "symbol": "BTC/USDT:USDT",
            "fundingRate": 0.0001 * day,
            "interval": "8h",
            "timestamp": START_MS + (day - 1) * DAY_MS,
        }
        for day in days
    ]
    oi = [
        {
            "symbol": "BTC/USDT:USDT",
            "openInterestAmount": float(100 * day),
            "openInterestValue": float(200_000 * day),
            "timestamp": START_MS + (day - 1) * DAY_MS,
        }
        for day in days
    ]
    return funding, oi


class TestCcxtDerivativesHistory:
    @pytest.mark.asyncio
    async def test_paginates_funding_and_open_interest_with_coverage(self) -> None:
        funding, oi = _deriv_rows([1, 2, 3, 4, 5])
        exchange = _FakeDerivativesExchange(funding, oi)
        provider, ctx, http = _deriv_provider(exchange)
        request = _request(
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 5, tzinfo=UTC),
        )

        series = await provider.fetch_derivatives_history(_deriv_asset(), request)

        by_kind = {item.kind: item for item in series}
        assert set(by_kind) == {
            "funding_rate",
            "funding_interval_hours",
            "open_interest_contracts",
            "open_interest_base",
            "open_interest_quote",
        }
        assert len(exchange.funding_calls) == 3  # pages of two, two, then one
        assert len(exchange.oi_calls) == 3
        assert [c.close for c in by_kind["funding_rate"].candles] == pytest.approx(
            [0.0001, 0.0002, 0.0003, 0.0004, 0.0005]
        )
        assert [c.close for c in by_kind["funding_interval_hours"].candles] == [8.0] * 5
        # contractSize=2 means base OI is twice the contract count.
        assert [c.close for c in by_kind["open_interest_contracts"].candles] == [
            100.0,
            200.0,
            300.0,
            400.0,
            500.0,
        ]
        assert [c.close for c in by_kind["open_interest_base"].candles] == [
            200.0,
            400.0,
            600.0,
            800.0,
            1000.0,
        ]
        assert [c.close for c in by_kind["open_interest_quote"].candles] == [
            200_000.0,
            400_000.0,
            600_000.0,
            800_000.0,
            1_000_000.0,
        ]
        for item in series:
            coverage = item.coverage
            assert coverage is not None and coverage.complete is True
            assert coverage.truncated is False
            assert coverage.calls == 3
        assert any(key == "history:stub:funding_rate:1d" for key in ctx.provenance)
        await http.aclose()

    @pytest.mark.asyncio
    async def test_gap_and_truncation_follow_the_history_coverage_contract(self) -> None:
        funding, oi = _deriv_rows([1, 2, 4, 5])
        exchange = _FakeDerivativesExchange(funding, oi)
        provider, _ctx, http = _deriv_provider(exchange, history_max_calls=2)
        request = _request(
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 8, tzinfo=UTC),
        )

        series = await provider.fetch_derivatives_history(_deriv_asset(), request)

        funding_series = next(item for item in series if item.kind == "funding_rate")
        coverage = funding_series.coverage
        assert coverage is not None
        assert coverage.truncated is True
        assert coverage.complete is False
        assert coverage.calls == 2
        assert len(coverage.gaps) == 1
        assert coverage.gaps[0].missing == 1
        assert coverage.missing == 4  # 8 expected intervals, 4 observed
        await http.aclose()

    @pytest.mark.asyncio
    async def test_non_dict_history_records_are_skipped(self) -> None:
        funding, oi = _deriv_rows([1])
        funding_rows: list[object] = [*funding, None, "not-a-record"]
        oi_rows: list[object] = [*oi, False]
        exchange = _FakeDerivativesExchange(funding_rows, oi_rows)  # type: ignore[arg-type]
        provider, _ctx, http = _deriv_provider(exchange)

        series = await provider.fetch_derivatives_history(_deriv_asset(), _request())

        by_kind = {item.kind: item for item in series}
        assert [c.close for c in by_kind["funding_rate"].candles] == [0.0001]
        assert [c.close for c in by_kind["open_interest_contracts"].candles] == [100.0]
        await http.aclose()

    @pytest.mark.asyncio
    async def test_unsupported_exchange_feeds_are_skipped_not_failed(self) -> None:
        exchange = _FakeDerivativesExchange([], [], has_funding=False, has_oi=False)
        provider, ctx, http = _deriv_provider(exchange)

        series = await provider.fetch_derivatives_history(
            _deriv_asset(), _request()
        )

        assert series == ()
        assert ctx.errors == []
        reasons = [(item.provider, item.reason) for item in ctx.skipped]
        assert reasons == [
            ("ccxt:stub:funding_rate_history", "stub does not support fetchFundingRateHistory"),
            ("ccxt:stub:open_interest_history", "stub does not support fetchOpenInterestHistory"),
        ]
        await http.aclose()


class _FakeDerivativesProvider(_FakeHistoryProvider):
    name = "fakederiv"
    supports = frozenset({Capability.RESOLVE, Capability.HISTORY})
    supports_derivatives_history = True

    async def fetch_derivatives_history(
        self, asset: ResolvedAsset, request: HistoryRequest
    ) -> tuple[HistorySeries, ...]:
        funding = HistorySeries(
            source="fakederiv:btc",
            symbol="BTC",
            timeframe=request.timeframe,
            quote_currency="USD",
            kind="funding_rate",
            candles=(
                HistoryCandle(timestamp=datetime(2024, 1, 1, tzinfo=UTC), close=0.0001),
                HistoryCandle(timestamp=datetime(2024, 1, 2, tzinfo=UTC), close=0.0002),
            ),
            coverage=build_coverage(
                [datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC)],
                request,
                calls=2,
            ),
            provenance=provenance_for(
                source="fakederiv:btc:funding_rate",
                capability=Capability.HISTORY,
            ),
        )
        oi = HistorySeries(
            source="fakederiv:btc",
            symbol="BTC",
            timeframe=request.timeframe,
            quote_currency="USD",
            kind="open_interest_quote",
            candles=(
                HistoryCandle(timestamp=datetime(2024, 1, 1, tzinfo=UTC), close=1000.0),
                HistoryCandle(timestamp=datetime(2024, 1, 2, tzinfo=UTC), close=2000.0),
            ),
            coverage=build_coverage(
                [datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC)],
                request,
                calls=2,
                truncated=True,
            ),
        )
        return funding, oi


class TestDerivativesHistoryOrchestration:
    @pytest.mark.asyncio
    async def test_include_derivatives_exposes_series_and_records(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(_FakeDerivativesProvider,), config=Config(cache_ttl=0))
        result = await kit.get_history("BTC", timeframe="1d", include_derivatives=True)

        assert {s.kind for s in result.derivative_series} == {
            "funding_rate",
            "open_interest_quote",
        }
        assert result.request.include_derivatives is True
        assert not any(m.field == "history.derivatives" for m in result.data_quality.missing)
        payload = result.to_dict()
        assert payload["request"]["include_derivatives"] is True
        assert {s["kind"] for s in payload["series"]} == {
            "ohlcv",
            "funding_rate",
            "open_interest_quote",
        }
        records = result.to_records()
        assert len(records["derivatives"]) == 4
        assert {row["kind"] for row in records["derivatives"]} == {
            "funding_rate",
            "open_interest_quote",
        }
        frames = result.to_dataframes()
        assert "derivatives" in frames
        assert list(frames["derivatives"].columns) == [
            "source",
            "symbol",
            "timeframe",
            "kind",
            "value",
        ]
        assert HistoryResult.from_dict(payload).derivative_series == result.derivative_series

    @pytest.mark.asyncio
    async def test_default_history_output_is_unchanged(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(_FakeDerivativesProvider,), config=Config(cache_ttl=0))
        result = await kit.get_history("BTC", timeframe="1d")

        assert result.series and all(s.kind == "ohlcv" for s in result.series)
        assert result.derivative_series == ()
        assert "include_derivatives" not in result.to_dict()["request"]
        assert set(result.to_records()) == {"history", "consensus"}
        assert set(result.to_dataframes()) <= {"history", "consensus"}

    @pytest.mark.asyncio
    async def test_unsupported_provider_is_recorded_as_skipped(self) -> None:
        from tickerkit.core import TickerKit

        kit = TickerKit(providers=(_FakeHistoryProvider,), config=Config(cache_ttl=0))
        result = await kit.get_history("BTC", timeframe="1d", include_derivatives=True)

        assert result.series and all(s.kind == "ohlcv" for s in result.series)
        assert any(
            item.provider == "fakehist" and "derivatives history not supported" in item.reason
            for item in result.data_quality.providers_skipped
        )
        assert any(m.field == "history.derivatives" for m in result.data_quality.missing)
        assert result.data_quality.usable is True


class TestDerivativesHistoryCli:
    def test_cli_flag_passes_include_derivatives_and_csv_exposes_rows(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import asyncio
        import csv
        import io

        import tickerkit
        from tickerkit import cli

        kit = tickerkit.TickerKit(
            providers=(_FakeDerivativesProvider,), config=Config(cache_ttl=0)
        )
        history = asyncio.run(
            kit.get_history("BTC", timeframe="1d", include_derivatives=True)
        )
        seen: dict[str, object] = {}

        async def fake(*_: object, **kwargs: object) -> HistoryResult:
            seen.update(kwargs)
            return history

        monkeypatch.setattr(cli, "aget_history", fake)
        assert cli.main(["BTC", "--history", "--derivatives", "--csv"]) == 0
        rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
        assert seen["include_derivatives"] is True
        assert {row["kind"] for row in rows} >= {"funding_rate", "open_interest_quote"}
        # CSV includes the consensus rows too.
        assert any(row.get("close") == "42001.0" for row in rows)
