"""ccxt provider: exchange-direct market data.

Docs (read before writing this adapter, per project rule):
  * Manual / Overview     — https://docs.ccxt.com/en/latest/exchanges.html
  * Manual / Markets      — https://docs.ccxt.com/#markets
  * Manual / Implicit API — https://docs.ccxt.com/#implicit-api
  * Manual / Error Handling — https://docs.ccxt.com/#error-handling

Facts this adapter depends on, all from the pages above:
  * Every exchange class implements the same *unified* public methods: ``fetch_ticker``,
    ``fetch_tickers``, ``fetch_order_book``, ``fetch_trades``, ``fetch_ohlcv``,
    ``load_markets``. Support is **not** uniform, so ``exchange.has[...]`` must be checked
    before every call — this adapter never assumes.
  * ``load_markets`` populates ``exchange.markets`` keyed by unified symbol such as
    ``"BTC/USDT"``; each market dict carries ``base``, ``quote``, ``type`` (spot/swap/
    future), ``active`` and ``spot/swap/future``.
  * ``exchange.rateLimit`` is the exchange's own documented request weight in
    **milliseconds**; tickerkit reads it at runtime instead of hardcoding limits.
  * Ticker dicts carry ``bid``/``ask``/``last``/``quoteVolume``/``baseVolume`` and a
    millisecond ``timestamp``.
  * ``fetch_order_book`` returns ``{"bids": [[price, amount], ...],
    "asks": [[price, amount], ...], "timestamp": ...}`` with bids descending.
  * ``fetch_ohlcv`` returns ``[[ts_ms, open, high, low, close, volume], ...]``.
  * ``fetch_trades`` returns ``[{"timestamp", "price", "amount", "side", "id", ...}, ...]``.
  * Derivatives are exposed through the ``has`` keys ``fetchFundingRate``,
    ``fetchOpenInterest``, ``fetchMarkPrice``, ``fetchIndexPrice``; funding rate is a
    fractional rate per the exchange's funding interval.

Only public, unauthenticated endpoints are used.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import timedelta
from typing import Any, cast

import ccxt.async_support as ccxt_async

from ..capabilities import Capability
from ..errors import ProviderError, UnsupportedCapability
from ..history import build_coverage, interval_seconds, normalise_candles
from ..models import (
    Candle,
    DerivativesData,
    HistoryCandle,
    HistoryRequest,
    HistorySeries,
    OHLCVSeries,
    OrderBook,
    Trade,
    VenueTicker,
    as_utc,
    finite,
    utcnow,
)
from ..normalise import (
    book_levels,
    dedupe_sorted_candles,
    depth_within,
    epoch_ms_to_utc,
    imbalance_from,
    spread_from,
)
from ..resolve import MarketRef, ResolvedAsset
from .base import Provider, classify_error, provenance_for
from .ccxt_helpers import (
    _candles_from_rows,
    _deriv_page_limit,
    _epoch_ms,
    _exchange_max_limit,
    _exchange_url,
    _funding_interval_hours,
    _ohlcv_fetcher,
    _paginate_ohlcv,
    _paginate_records,
    _parse_interval,
    _prefer_quote,
    _rank_markets,
    _record_rows,
    _record_timestamp,
    _valid_ohlcv_row,
)

#: Maps a ccxt ``has`` key to the snapshot field it would populate, for reporting.
_CAP_FIELD: dict[str, str] = {
    "fetchFundingRate": "funding_rate",
    "fetchOpenInterest": "open_interest",
    "fetchMarkPrice": "mark_price",
    "fetchIndexPrice": "index_price",
}

#: Depth bands reported for every order book, as fractions of the mid.
DEPTH_BANDS: tuple[float, ...] = (0.005, 0.01, 0.02)


class CcxtProvider(Provider):
    """Exchange-direct data via ``ccxt.async_support``."""

    name = "ccxt"
    supports = frozenset(
        {
            Capability.RESOLVE,
            Capability.VENUE_TICKER,
            Capability.ORDERBOOK,
            Capability.TRADES,
            Capability.OHLCV,
            Capability.HISTORY,
            Capability.DERIVATIVES,
        }
    )

    supports_derivatives_history = True

    def __init__(self, context: Any) -> None:
        super().__init__(context)
        self._exchanges: dict[str, Any] = {}

    # -- lifecycle --------------------------------------------------------------------

    def _exchange(self, exchange_id: str) -> Any:
        """Instantiate (once) an async ccxt exchange with our timeout settings."""
        if exchange_id not in self._exchanges:
            # Only ccxt's registered exchange ids are valid; a raw getattr() would also
            # accept module internals such as ``__loader__``.
            if exchange_id not in ccxt_async.exchanges or not hasattr(ccxt_async, exchange_id):
                raise UnsupportedCapability(f"ccxt has no exchange id {exchange_id!r}")
            cls = getattr(ccxt_async, exchange_id)
            self._exchanges[exchange_id] = cls(
                {
                    "enableRateLimit": True,
                    "timeout": int(self.ctx.config.http_timeout * 1000),
                }
            )
        return self._exchanges[exchange_id]

    async def aclose(self) -> None:
        for exchange in self._exchanges.values():
            await exchange.close()
        self._exchanges.clear()

    async def _load_markets(self, exchange_id: str) -> Any:
        exchange = self._exchange(exchange_id)
        await exchange.load_markets()
        return exchange

    # -- resolve ----------------------------------------------------------------------

    async def resolve(self, query: str) -> ResolvedAsset | None:
        """Discover tradable markets for the base symbol across the configured venues."""
        from ..resolve import normalise_query

        base = normalise_query(query)
        quote = self.ctx.config.quote_currency
        spot: list[MarketRef] = []
        derivative: list[MarketRef] = []
        notes: list[str] = []

        spot_ids = self.ctx.config.exchanges
        perp_ids = self.ctx.config.perp_exchanges
        scans = [
            *((eid, False) for eid in spot_ids),
            *((eid, True) for eid in perp_ids),
        ]
        outcomes = await asyncio.gather(
            *(
                self._scan_exchange(eid, base, quote, spot, derivative, notes, derivatives=perp)
                for eid, perp in scans
            ),
            return_exceptions=True,
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                self.ctx.note_error(self.name, Capability.RESOLVE, outcome)
        if not spot and not derivative:
            return None
        return ResolvedAsset(
            query=query,
            symbol=base,
            spot_markets=tuple(spot),
            derivative_markets=tuple(derivative),
            notes=tuple(notes),
        )

    async def _scan_exchange(
        self,
        exchange_id: str,
        base: str,
        quote: str,
        spot: list[MarketRef],
        derivative: list[MarketRef],
        notes: list[str],
        *,
        derivatives: bool = False,
    ) -> None:
        """Find the best market for ``base`` on one exchange. Never raises."""
        try:
            exchange = await self._load_markets(exchange_id)
        except Exception as exc:
            self.ctx.note_error(self.name, Capability.RESOLVE, exc)
            notes.append(f"{exchange_id}: markets unavailable ({type(exc).__name__})")
            return

        candidates = [
            MarketRef(
                exchange=exchange_id,
                symbol=symbol,
                quote_currency=str(market.get("quote") or "").upper(),
                kind=str(market.get("type") or "spot"),
            )
            for symbol, market in exchange.markets.items()
            if str(market.get("base") or "").upper() == base
            and market.get("active", True)
        ]
        wanted = {"swap", "future"} if derivatives else {"spot"}
        candidates = [c for c in candidates if c.kind in wanted]
        if not candidates:
            kind_label = "perp" if derivatives else "spot"
            notes.append(f"{exchange_id}: no {kind_label} {base}/{quote} market")
            return

        # A market quoted in EUR/GBP/BTC cannot be mixed into a USD consensus without an
        # explicit FX conversion, which this adapter does not perform. Drop it and say
        # so; relabelling the quote would report a foreign-currency number as USD.
        rejected = sorted(
            {
                c.quote_currency
                for c in candidates
                if not self.ctx.config.is_quote_equivalent(c.quote_currency)
            }
        )
        candidates = [
            c for c in candidates if self.ctx.config.is_quote_equivalent(c.quote_currency)
        ]
        if rejected:
            notes.append(
                f"{exchange_id}: ignored {base} market(s) quoted in "
                f"{', '.join(rejected)} (not {quote}-equivalent)"
            )
        if not candidates:
            kind_label = "perp" if derivatives else "spot"
            notes.append(
                f"{exchange_id}: no {kind_label} {base} market in a "
                f"{quote}-equivalent quote"
            )
            return

        bucket = derivative if derivatives else spot
        bucket.extend(_rank_markets(candidates, derivatives, quote))
        picked = _rank_markets(candidates, derivatives, quote)[0]
        notes.append(f"{exchange_id}: selected {picked.symbol} ({picked.kind})")

    # -- helpers ----------------------------------------------------------------------

    def _market_for(self, asset: ResolvedAsset, exchange_id: str) -> MarketRef | None:
        refs = asset.markets_for(exchange_id)
        return _prefer_quote(
            refs,
            self.ctx.config.quote_currency,
            self._quote_equivalents(),
        )

    def _quote_equivalents(self) -> frozenset[str]:
        """Quotes this config permits in place of the target quote."""
        if self.ctx.config.quote_currency.upper() != "USD":
            return frozenset()
        return frozenset(c.upper() for c in self.ctx.config.fiat_equivalent_stablecoins)

    def _quote_note(self, market: MarketRef) -> tuple[str, ...]:
        """Provenance note for a stablecoin-denominated market, if one applies."""
        if market.quote_currency.upper() == self.ctx.config.quote_currency.upper():
            return ()
        return (
            f"quoted in {market.quote_currency}; read as "
            f"{self.ctx.config.quote_currency} via the configured "
            "fiat-equivalent stablecoin assumption",
        )

    def _deriv_for(self, asset: ResolvedAsset, exchange_id: str) -> MarketRef | None:
        """Prefer the perpetual; fall back to the first dated contract."""
        refs = tuple(
            ref
            for ref in asset.derivatives_for(exchange_id)
            if self.ctx.config.is_quote_equivalent(ref.quote_currency)
        )
        if not refs:
            return None
        swaps = [r for r in refs if r.kind == "swap"]
        return swaps[0] if swaps else refs[0]

    async def _deepest_market(
        self,
        exchange: Any,
        asset: ResolvedAsset,
        exchange_id: str,
        timeframe: str,
        start_ms: int,
    ) -> tuple[MarketRef | None, int]:
        """Pick the market whose history goes back furthest.

        Quote preference alone is not enough for history: Binance now lists a spot
        ``BTC/USD`` fiat pair with a far shorter history than ``BTC/USDT``, and picking
        the better-quoted pair would silently return a short series for a deep request.
        Each candidate is probed from ``start_ms`` and the one whose oldest candle is
        earliest wins; ties fall back to the best-quoted of those. The probe cost is
        counted in the returned series' ``calls``.
        """
        best = self._market_for(asset, exchange_id)
        candidates = _rank_markets(
            [
                ref
                for ref in asset.markets_for(exchange_id)
                if self.ctx.config.is_quote_equivalent(ref.quote_currency)
            ],
            False,
            self.ctx.config.quote_currency,
        )
        if best is None:
            # ``_market_for`` applies the stricter ``_prefer_quote`` preference list,
            # which may reject a quote the config itself accepts (a custom stablecoin).
            # The filtered candidate list is the authority here, so do not drop history
            # silently in that case.
            best = candidates[0] if candidates else None
        if best is None or len(candidates) <= 1:
            return best, 0
        oldest_by: dict[str, int] = {}
        probe_calls = 0
        for candidate in candidates:
            try:
                rows = await exchange.fetch_ohlcv(
                    candidate.symbol, timeframe, since=start_ms, limit=3
                )
            except Exception as exc:
                self.ctx.note_error(self.name, Capability.HISTORY, exc)
                continue
            probe_calls += 1
            rows_obj: object = rows
            if isinstance(rows_obj, list) and rows_obj:
                page = cast("list[object]", rows_obj)
                first_row = page[0]
                if isinstance(first_row, (list, tuple)):
                    entries = cast("Sequence[object]", first_row)
                    if entries:
                        oldest = finite(entries[0])
                        if oldest is not None:
                            oldest_by[candidate.symbol] = int(oldest)
        if not oldest_by:
            return best, probe_calls
        deepest = min(oldest_by, key=oldest_by.__getitem__)
        for candidate in candidates:
            if candidate.symbol == deepest:
                return candidate, probe_calls
        return best, probe_calls

    def _supports(self, exchange: Any, key: str) -> bool:
        """Whether ``exchange.has[key]`` means the venue genuinely implements it.

        ccxt uses the string ``"emulated"`` to mark a method that only *synthesises* a
        plausible response (bybit's ``fetchFundingRate`` returns a constant 0.0001).
        Reporting such a value would be fabricating data, so it is treated as
        unsupported and recorded in ``data_quality.missing`` instead.
        """
        value = exchange.has.get(key)
        if isinstance(value, str):
            return value != "emulated"
        return bool(value)

    # -- venue tickers ----------------------------------------------------------------

    async def fetch_venue_tickers(self, asset: ResolvedAsset) -> tuple[VenueTicker, ...]:
        results = await asyncio.gather(
            *(self._fetch_ticker_one(eid, asset) for eid in self.ctx.config.exchanges),
            return_exceptions=True,
        )
        out: list[VenueTicker] = []
        for exchange_id, result in zip(self.ctx.config.exchanges, results, strict=True):
            if isinstance(result, BaseException):
                self.ctx.note_error(self.name, Capability.VENUE_TICKER, result)
                continue
            if result is None:
                self.ctx.note_missing(
                    f"venues.{exchange_id}",
                    f"no active {self.ctx.config.quote_currency}-equivalent market "
                    f"for {asset.symbol}",
                )
                continue
            out.append(result)
        return tuple(out)

    async def _fetch_ticker_one(self, exchange_id: str, asset: ResolvedAsset) -> VenueTicker | None:
        market = self._market_for(asset, exchange_id)
        if market is None:
            return None
        exchange = await self._load_markets(exchange_id)
        if not self._supports(exchange, "fetchTicker"):
            raise UnsupportedCapability(f"{exchange_id} does not support fetchTicker")

        raw = cast(dict[str, Any], await exchange.fetch_ticker(market.symbol))
        bid = finite(raw.get("bid"))
        ask = finite(raw.get("ask"))
        spread, spread_bps = spread_from(bid, ask)
        timestamp = epoch_ms_to_utc(raw.get("timestamp"))
        notes = self._quote_note(market)

        prov = provenance_for(
            source=f"ccxt:{exchange_id}:fetch_ticker",
            capability=Capability.VENUE_TICKER,
            exchange_timestamp=timestamp,
            url=_exchange_url(exchange),
            notes=notes,
        )
        self.ctx.record(f"venue:{exchange_id}", prov)

        return VenueTicker(
            exchange=exchange_id,
            symbol=market.symbol,
            quote_currency=market.quote_currency,
            bid=bid,
            ask=ask,
            last=finite(raw.get("last")),
            spread=spread,
            spread_bps=spread_bps,
            volume_24h_base=finite(raw.get("baseVolume")),
            volume_24h_quote=finite(raw.get("quoteVolume")),
            timestamp=timestamp,
            provenance=prov,
        )

    # -- order book -------------------------------------------------------------------

    async def fetch_orderbooks(self, asset: ResolvedAsset) -> tuple[OrderBook, ...]:
        results = await asyncio.gather(
            *(self._fetch_book_one(eid, asset) for eid in self.ctx.config.exchanges),
            return_exceptions=True,
        )
        out: list[OrderBook] = []
        for _exchange_id, result in zip(self.ctx.config.exchanges, results, strict=True):
            if isinstance(result, BaseException):
                self.ctx.note_error(self.name, Capability.ORDERBOOK, result)
                continue
            if result is not None:
                out.append(result)
        return tuple(out)

    async def _fetch_book_one(self, exchange_id: str, asset: ResolvedAsset) -> OrderBook | None:
        market = self._market_for(asset, exchange_id)
        if market is None:
            return None
        exchange = await self._load_markets(exchange_id)
        if not self._supports(exchange, "fetchOrderBook"):
            raise UnsupportedCapability(f"{exchange_id} does not support fetchOrderBook")

        raw = cast(dict[str, Any], await exchange.fetch_order_book(
            market.symbol, limit=self.ctx.config.orderbook_depth
        ))
        bids = book_levels(raw.get("bids"), ascending=False)
        asks = book_levels(raw.get("asks"), ascending=True)
        if not bids or not asks:
            self.ctx.note_missing(f"orderbook.{exchange_id}", "empty book returned by exchange")
            return None

        best_bid = bids[0].price
        best_ask = asks[0].price
        spread, spread_bps = spread_from(best_bid, best_ask)
        mid = (best_bid + best_ask) / 2 if best_ask >= best_bid else None
        bid_depth = sum(lvl.amount for lvl in bids)
        ask_depth = sum(lvl.amount for lvl in asks)
        timestamp = epoch_ms_to_utc(raw.get("timestamp"))

        prov = provenance_for(
            source=f"ccxt:{exchange_id}:fetch_order_book",
            capability=Capability.ORDERBOOK,
            exchange_timestamp=timestamp,
            url=_exchange_url(exchange),
            notes=self._quote_note(market),
        )
        self.ctx.record(f"orderbook:{exchange_id}", prov)

        return OrderBook(
            exchange=exchange_id,
            symbol=market.symbol,
            quote_currency=market.quote_currency,
            bids=bids,
            asks=asks,
            best_bid=best_bid,
            best_ask=best_ask,
            mid=mid,
            spread=spread,
            spread_bps=spread_bps,
            bid_depth_base=bid_depth,
            ask_depth_base=ask_depth,
            depth_quote_within=depth_within(bids, asks, DEPTH_BANDS, mid),
            imbalance=imbalance_from(bid_depth, ask_depth),
            timestamp=timestamp,
            provenance=prov,
        )

    # -- trades -----------------------------------------------------------------------

    async def fetch_trades(self, asset: ResolvedAsset) -> tuple[Trade, ...]:
        results = await asyncio.gather(
            *(self._fetch_trades_one(eid, asset) for eid in self.ctx.config.exchanges),
            return_exceptions=True,
        )
        out: list[Trade] = []
        for _exchange_id, result in zip(self.ctx.config.exchanges, results, strict=True):
            if isinstance(result, BaseException):
                self.ctx.note_error(self.name, Capability.TRADES, result)
                continue
            out.extend(result or ())
        out.sort(key=lambda t: t.timestamp, reverse=True)
        return tuple(out[: self.ctx.config.trades_limit])

    async def _fetch_trades_one(self, exchange_id: str, asset: ResolvedAsset) -> tuple[Trade, ...]:
        market = self._market_for(asset, exchange_id)
        if market is None:
            return ()
        exchange = await self._load_markets(exchange_id)
        if not self._supports(exchange, "fetchTrades"):
            raise UnsupportedCapability(f"{exchange_id} does not support fetchTrades")

        raw: object = await exchange.fetch_trades(
            market.symbol, limit=self.ctx.config.trades_limit
        )
        trades: list[Trade] = []
        rows = cast("list[object]", raw) if isinstance(raw, list) else []
        for row_obj in rows:
            if not isinstance(row_obj, dict):
                continue
            record = cast("dict[str, Any]", row_obj)
            ts = epoch_ms_to_utc(record.get("timestamp"))
            price = finite(record.get("price"))
            amount = finite(record.get("amount"))
            if ts is None or price is None or amount is None:
                continue
            trades.append(
                Trade(
                    exchange=exchange_id,
                    symbol=market.symbol,
                    timestamp=ts,
                    price=price,
                    amount=amount,
                    side=record.get("side"),
                    trade_id=str(record["id"]) if record.get("id") is not None else None,
                )
            )
        return tuple(trades)

    # -- ohlcv ------------------------------------------------------------------------

    async def fetch_ohlcv(self, asset: ResolvedAsset) -> tuple[OHLCVSeries, ...]:
        results = await asyncio.gather(
            *(
                self._fetch_ohlcv_one(exchange_id, asset, timeframe)
                for exchange_id in self.ctx.config.exchanges
                for timeframe in self.ctx.config.ohlcv_timeframes
            ),
            return_exceptions=True,
        )
        # Flatten (exchange, timeframe) pairs in the same order as the gather() above.
        pairs = [
            (exchange_id, timeframe)
            for exchange_id in self.ctx.config.exchanges
            for timeframe in self.ctx.config.ohlcv_timeframes
        ]
        out: list[OHLCVSeries] = []
        for (_exchange_id, _timeframe), result in zip(pairs, results, strict=True):
            if isinstance(result, BaseException):
                self.ctx.note_error(self.name, Capability.OHLCV, result)
                continue
            if result is not None:
                out.append(result)
        return tuple(out)

    async def _fetch_ohlcv_one(
        self, exchange_id: str, asset: ResolvedAsset, timeframe: str
    ) -> OHLCVSeries | None:
        market = self._market_for(asset, exchange_id)
        if market is None:
            return None
        exchange = await self._load_markets(exchange_id)
        if not self._supports(exchange, "fetchOHLCV"):
            raise UnsupportedCapability(f"{exchange_id} does not support fetchOHLCV")

        raw_obj: object = await exchange.fetch_ohlcv(
            market.symbol, timeframe, limit=self.ctx.config.ohlcv_limit
        )
        raw = (
            cast("list[object]", raw_obj)
            if isinstance(raw_obj, (list, tuple))
            else []
        )
        candles: list[Candle] = []
        malformed = 0
        for row in raw:
            parsed = _valid_ohlcv_row(row)
            if parsed is None:
                malformed += 1
                continue
            ts, o, h, low_, c, v = parsed
            candles.append(
                Candle(timestamp=ts, open=o, high=h, low=low_, close=c, volume=v)
            )
        candles_ordered, duplicates = dedupe_sorted_candles(candles)
        if malformed or duplicates:
            problems = []
            if malformed:
                problems.append(f"{malformed} invalid bar(s) dropped")
            if duplicates:
                problems.append(f"{duplicates} duplicate timestamp(s) collapsed")
            self.ctx.note_discrepancy(
                kind="candle_invalid",
                detail=(
                    f"{exchange_id} {timeframe} OHLCV response was not usable: "
                    + "; ".join(problems)
                ),
                left_source=f"ccxt:{exchange_id}",
            )
        if not candles_ordered:
            return None
        candles = list(candles_ordered)

        prov = provenance_for(
            source=f"ccxt:{exchange_id}:fetch_ohlcv",
            capability=Capability.OHLCV,
            exchange_timestamp=candles[-1].timestamp,
            url=_exchange_url(exchange),
            notes=(f"timeframe={timeframe}", *self._quote_note(market)),
        )
        self.ctx.record(f"ohlcv:{exchange_id}:{timeframe}", prov)
        return OHLCVSeries(
            exchange=exchange_id,
            symbol=market.symbol,
            timeframe=timeframe,
            quote_currency=market.quote_currency,
            candles=tuple(candles),
            provenance=prov,
        )

    # -- deep history -----------------------------------------------------------------

    async def fetch_history(
        self, asset: ResolvedAsset, request: HistoryRequest
    ) -> tuple[HistorySeries, ...]:
        """Walk each venue back to the requested start, paginating as needed.

        Unlike :meth:`fetch_ohlcv` (a single recent page used to decorate a snapshot),
        this pages forward from ``request.start`` until the window is covered, the venue
        runs out of data, or ``history_max_calls`` is hit — in which case the series is
        marked truncated rather than silently short.
        """
        results = await asyncio.gather(
            *(self._fetch_history_one(eid, asset, request) for eid in self.ctx.config.exchanges),
            return_exceptions=True,
        )
        out: list[HistorySeries] = []
        for _exchange_id, result in zip(self.ctx.config.exchanges, results, strict=True):
            if isinstance(result, BaseException):
                self.ctx.note_error(self.name, Capability.HISTORY, result)
                continue
            if result is not None:
                out.append(result)
        return tuple(out)

    async def _fetch_history_one(
        self, exchange_id: str, asset: ResolvedAsset, request: HistoryRequest
    ) -> HistorySeries | None:
        market = self._market_for(asset, exchange_id)
        if market is None:
            return None
        exchange = await self._load_markets(exchange_id)
        if not self._supports(exchange, "fetchOHLCV"):
            raise UnsupportedCapability(f"{exchange_id} does not support fetchOHLCV")

        interval = interval_seconds(request.timeframe)
        if interval is None:
            raise UnsupportedCapability(f"unsupported timeframe {request.timeframe!r}")

        page_limit = _exchange_max_limit(exchange)
        if request.limit is not None and request.limit > 0:
            page_limit = min(page_limit, request.limit)
        max_calls = max(1, self.ctx.config.history_max_calls)
        end_ms = _epoch_ms(request.end)
        if end_ms is None:
            end_ms = int(utcnow().timestamp() * 1000)
        start_ms = _epoch_ms(request.start)

        probe_calls = 0
        if start_ms is not None:
            # Prefer the deepest market, not the best-quoted one. Binance lists a new
            # BTC/USD fiat pair whose history starts after the USDT pair's, so the exact-
            # quote preference would silently return a short series for a deep request.
            market, probe_calls = await self._deepest_market(
                exchange, asset, exchange_id, request.timeframe, start_ms
            )
        assert market is not None  # guarded at the top of this method
        fetch = _ohlcv_fetcher(exchange, market.symbol, request.timeframe)

        if start_ms is None:
            # No start: the conventional reading is "the most recent `limit` candles".
            raw = await fetch(None, page_limit)
            calls, truncated = 1, False
        else:
            raw, calls, truncated = await _paginate_ohlcv(
                fetch,
                interval_ms=interval * 1000,
                start_ms=start_ms,
                end_ms=end_ms,
                page_limit=page_limit,
                max_calls=max_calls,
            )
        walk_calls = calls  # before depth-probe costs are folded in
        calls += probe_calls
        history_candles, dropped = _candles_from_rows(raw)
        if dropped:
            self.ctx.note_discrepancy(
                kind="candle_invalid",
                detail=(
                    f"{exchange_id} {request.timeframe} history response carried "
                    f"{dropped} invalid bar(s) that were dropped"
                ),
                left_source=f"ccxt:{exchange_id}",
            )
        candles = normalise_candles(history_candles, request)
        note: str | None = None
        if request.start is not None and history_candles:
            start = as_utc(request.start)
            tolerance = timedelta(seconds=interval * 2)
            earliest = min(c.timestamp for c in history_candles)
            newest = max(c.timestamp for c in history_candles)
            end_dt = epoch_ms_to_utc(end_ms)
            if earliest > start + tolerance:
                at_recent_edge = (
                    end_dt is not None and newest >= end_dt - tolerance
                )
                if walk_calls <= 1 and at_recent_edge:
                    # Kraken returns only its most recent ~720 bars whatever ``since``
                    # says. That is a silent wrong-range answer, so it is labelled as
                    # truncation: coverage must not read as "we simply asked for less".
                    truncated = True
                    note = (
                        f"{exchange_id} ignored 'since' and returned only its most recent "
                        f"window (earliest {earliest.isoformat()})"
                    )
                else:
                    # Reached the venue's genuine history floor (e.g. the asset listed
                    # late). Not a cap, so not truncated — but still not the full window,
                    # which ``complete=False`` already conveys.
                    note = (
                        f"{exchange_id} earliest available candle is {earliest.isoformat()}, "
                        f"later than the requested start {start.isoformat()}"
                    )

        prov = provenance_for(
            source=f"ccxt:{exchange_id}:fetch_ohlcv",
            capability=Capability.HISTORY,
            exchange_timestamp=candles[-1].timestamp if candles else None,
            url=_exchange_url(exchange),
            notes=(
                f"timeframe={request.timeframe}",
                f"calls={calls}",
                *self._quote_note(market),
            ),
        )
        self.ctx.record(f"history:{exchange_id}:{request.timeframe}", prov)
        return HistorySeries(
            source=f"ccxt:{exchange_id}",
            symbol=market.symbol,
            timeframe=request.timeframe,
            quote_currency=market.quote_currency,
            kind="ohlcv",
            candles=candles,
            coverage=build_coverage(
                [c.timestamp for c in candles],
                request,
                calls=calls,
                truncated=truncated,
                note=note,
            ),
            provenance=prov,
        )

    # -- derivatives history ----------------------------------------------------------

    async def fetch_derivatives_history(
        self, asset: ResolvedAsset, request: HistoryRequest
    ) -> tuple[HistorySeries, ...]:
        """Per-interval funding-rate/funding-interval/open-interest history.

        Walks the perpetual market's historical funding-rate and open-interest endpoints
        using the same pagination ceiling and coverage accounting as OHLCV history. An
        exchange that does not advertise one of these feeds is recorded as skipped, so a
        venue missing derivatives history never sinks the price history result.
        """
        results = await asyncio.gather(
            *(
                self._fetch_derivatives_history_one(eid, asset, request)
                for eid in self.ctx.config.perp_exchanges
            ),
            return_exceptions=True,
        )
        out: list[HistorySeries] = []
        for exchange_id, result in zip(
            self.ctx.config.perp_exchanges, results, strict=True
        ):
            if isinstance(result, BaseException):
                if classify_error(result) == "unsupported":
                    self.ctx.note_skipped(
                        f"ccxt:{exchange_id}",
                        str(result) or "derivatives history not supported",
                    )
                else:
                    self.ctx.note_error(self.name, Capability.HISTORY, result)
                continue
            if result:
                out.extend(result)
        return tuple(out)

    async def _fetch_derivatives_history_one(
        self, exchange_id: str, asset: ResolvedAsset, request: HistoryRequest
    ) -> tuple[HistorySeries, ...]:
        market = self._deriv_for(asset, exchange_id)
        if market is None:
            self.ctx.note_skipped(
                f"ccxt:{exchange_id}",
                f"no derivative market for {asset.symbol}; derivatives history skipped",
            )
            return ()
        exchange = await self._load_markets(exchange_id)
        interval = interval_seconds(request.timeframe)
        if interval is None:
            raise UnsupportedCapability(f"unsupported timeframe {request.timeframe!r}")

        market_meta: dict[str, Any] = {}
        markets = getattr(exchange, "markets", None)
        if isinstance(markets, dict):
            meta = cast("dict[str, Any]", markets).get(market.symbol)
            if isinstance(meta, dict):
                market_meta = cast("dict[str, Any]", meta)
        contract_size = finite(market_meta.get("contractSize")) or 1.0
        end_ms = _epoch_ms(request.end)
        if end_ms is None:
            end_ms = int(utcnow().timestamp() * 1000)
        start_ms = _epoch_ms(request.start)
        max_calls = max(1, self.ctx.config.history_max_calls)

        out: list[HistorySeries] = []
        if self._supports(exchange, "fetchFundingRateHistory"):
            try:
                out.extend(
                    await self._funding_history_series(
                        exchange,
                        exchange_id,
                        market,
                        request,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        max_calls=max_calls,
                    )
                )
            except Exception as exc:
                if classify_error(exc) == "unsupported":
                    self.ctx.note_skipped(
                        f"ccxt:{exchange_id}:funding_rate_history",
                        str(exc) or "fetchFundingRateHistory not supported",
                    )
                else:
                    self.ctx.note_error(self.name, Capability.HISTORY, exc)
        else:
            self.ctx.note_skipped(
                f"ccxt:{exchange_id}:funding_rate_history",
                f"{exchange_id} does not support fetchFundingRateHistory",
            )

        if self._supports(exchange, "fetchOpenInterestHistory"):
            try:
                out.extend(
                    await self._open_interest_history_series(
                        exchange,
                        exchange_id,
                        market,
                        request,
                        interval=interval,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        max_calls=max_calls,
                        contract_size=contract_size,
                    )
                )
            except Exception as exc:
                if classify_error(exc) == "unsupported":
                    self.ctx.note_skipped(
                        f"ccxt:{exchange_id}:open_interest_history",
                        str(exc) or "fetchOpenInterestHistory not supported",
                    )
                else:
                    self.ctx.note_error(self.name, Capability.HISTORY, exc)
        else:
            self.ctx.note_skipped(
                f"ccxt:{exchange_id}:open_interest_history",
                f"{exchange_id} does not support fetchOpenInterestHistory",
            )
        return tuple(out)

    async def _funding_history_series(
        self,
        exchange: Any,
        exchange_id: str,
        market: MarketRef,
        request: HistoryRequest,
        *,
        start_ms: int | None,
        end_ms: int,
        max_calls: int,
    ) -> list[HistorySeries]:
        page_limit = _deriv_page_limit(exchange, "fetchFundingRateHistory", 1000)

        async def fetch(since: int | None, limit: int) -> list[dict[str, Any]]:
            rows = await exchange.fetch_funding_rate_history(
                market.symbol, since=since, limit=limit
            )
            return cast("list[dict[str, Any]]", rows)

        if start_ms is None:
            raw = _record_rows(await fetch(None, page_limit))
            calls, truncated = 1, False
        else:
            raw, calls, truncated = await _paginate_records(
                fetch,
                start_ms=start_ms,
                end_ms=end_ms,
                page_limit=page_limit,
                max_calls=max_calls,
                step_ms=1,
            )
        rate_candles: list[HistoryCandle] = []
        interval_candles: list[HistoryCandle] = []
        for record in raw:
            timestamp = _record_timestamp(record)
            if timestamp is None:
                continue
            rate = finite(record.get("fundingRate"))
            if rate is not None:
                rate_candles.append(HistoryCandle(timestamp=timestamp, close=rate))
            interval_hours = _funding_interval_hours(record)
            if interval_hours is not None:
                interval_candles.append(
                    HistoryCandle(timestamp=timestamp, close=interval_hours)
                )

        out = self._build_derivative_series(
            exchange=exchange,
            exchange_id=exchange_id,
            market=market,
            request=request,
            kinds_and_candles=(
                ("funding_rate", rate_candles),
                ("funding_interval_hours", interval_candles),
            ),
            calls=calls,
            truncated=truncated,
        )
        if not any(series.kind == "funding_interval_hours" for series in out):
            self.ctx.note_missing(
                f"history.derivatives.funding_interval_hours.ccxt:{exchange_id}",
                f"{exchange_id} funding-rate history does not publish a funding interval",
            )
        if not out:
            self.ctx.note_missing(
                f"history.derivatives.ccxt:{exchange_id}",
                f"{exchange_id} returned no funding-rate history for this window",
            )
        return out

    async def _open_interest_history_series(
        self,
        exchange: Any,
        exchange_id: str,
        market: MarketRef,
        request: HistoryRequest,
        *,
        interval: int,
        start_ms: int | None,
        end_ms: int,
        max_calls: int,
        contract_size: float,
    ) -> list[HistorySeries]:
        page_limit = _deriv_page_limit(
            exchange,
            "fetchOpenInterestHistory",
            500,
            request_limit=request.limit,
        )

        async def fetch(since: int | None, limit: int) -> list[dict[str, Any]]:
            rows = await exchange.fetch_open_interest_history(
                market.symbol,
                request.timeframe,
                since=since,
                limit=limit,
            )
            return cast("list[dict[str, Any]]", rows)

        if start_ms is None:
            raw = _record_rows(await fetch(None, page_limit))
            calls, truncated = 1, False
        else:
            raw, calls, truncated = await _paginate_records(
                fetch,
                start_ms=start_ms,
                end_ms=end_ms,
                page_limit=page_limit,
                max_calls=max_calls,
                step_ms=interval * 1000,
            )
        contracts: list[HistoryCandle] = []
        bases: list[HistoryCandle] = []
        quotes: list[HistoryCandle] = []
        inverse = False
        for record in raw:
            timestamp = _record_timestamp(record)
            if timestamp is None:
                continue
            amount = finite(record.get("openInterestAmount"))
            if amount is None:
                amount = finite(record.get("openInterest"))
            value = finite(record.get("openInterestValue"))
            if value is None:
                value = finite(record.get("quoteVolume"))
            base = finite(record.get("openInterestBase"))
            if amount is not None:
                contracts.append(HistoryCandle(timestamp=timestamp, close=amount))
                if base is None:
                    if contract_size >= 1000:
                        inverse = True
                    else:
                        base = amount * contract_size
            if base is not None:
                bases.append(HistoryCandle(timestamp=timestamp, close=base))
            if value is not None:
                quotes.append(HistoryCandle(timestamp=timestamp, close=value))

        out = self._build_derivative_series(
            exchange=exchange,
            exchange_id=exchange_id,
            market=market,
            request=request,
            kinds_and_candles=(
                ("open_interest_contracts", contracts),
                ("open_interest_base", bases),
                ("open_interest_quote", quotes),
            ),
            calls=calls,
            truncated=truncated,
        )
        if inverse:
            self.ctx.note_missing(
                f"history.derivatives.open_interest_base.ccxt:{exchange_id}",
                f"contractSize={contract_size} indicates an inverse contract; "
                "open-interest base history was not converted to avoid wrong units",
            )
        if not out:
            self.ctx.note_missing(
                f"history.derivatives.ccxt:{exchange_id}",
                f"{exchange_id} returned no open-interest history for this window",
            )
        return out

    def _build_derivative_series(
        self,
        *,
        exchange: Any,
        exchange_id: str,
        market: MarketRef,
        request: HistoryRequest,
        kinds_and_candles: Sequence[tuple[str, list[HistoryCandle]]],
        calls: int,
        truncated: bool,
    ) -> list[HistorySeries]:
        note = f"walk stopped after {calls} page(s)" if truncated else None
        out: list[HistorySeries] = []
        for kind, candles in kinds_and_candles:
            ordered = normalise_candles(candles, request, align=True)
            if not ordered:
                continue
            coverage = build_coverage(
                [c.timestamp for c in ordered],
                request,
                calls=calls,
                truncated=truncated,
                note=note,
            )
            out.append(
                self._derivative_series(
                    exchange=exchange,
                    exchange_id=exchange_id,
                    market=market,
                    request=request,
                    kind=kind,
                    candles=ordered,
                    coverage=coverage,
                )
            )
        return out

    def _derivative_series(
        self,
        *,
        exchange: Any,
        exchange_id: str,
        market: MarketRef,
        request: HistoryRequest,
        kind: str,
        candles: tuple[HistoryCandle, ...],
        coverage: Any,
    ) -> HistorySeries:
        prov = provenance_for(
            source=f"ccxt:{exchange_id}:{kind}",
            capability=Capability.HISTORY,
            exchange_timestamp=candles[-1].timestamp if candles else None,
            url=_exchange_url(exchange),
            notes=(
                f"timeframe={request.timeframe}",
                f"calls={coverage.calls}",
                *self._quote_note(market),
            ),
        )
        self.ctx.record(f"history:{exchange_id}:{kind}:{request.timeframe}", prov)
        return HistorySeries(
            source=f"ccxt:{exchange_id}",
            symbol=market.symbol,
            timeframe=request.timeframe,
            quote_currency=market.quote_currency,
            kind=kind,
            candles=candles,
            coverage=coverage,
            provenance=prov,
        )

    # -- derivatives ------------------------------------------------------------------

    async def fetch_derivatives(self, asset: ResolvedAsset) -> tuple[DerivativesData, ...]:
        results = await asyncio.gather(
            *(self._fetch_derivs_one(eid, asset) for eid in self.ctx.config.perp_exchanges),
            return_exceptions=True,
        )
        out: list[DerivativesData] = []
        for _exchange_id, result in zip(self.ctx.config.perp_exchanges, results, strict=True):
            if isinstance(result, BaseException):
                self.ctx.note_error(self.name, Capability.DERIVATIVES, result)
                continue
            if result is not None:
                out.append(result)
        return tuple(out)

    async def _deriv_subcap(
        self,
        exchange_id: str,
        field_name: str,
        method_name: str,
        call: Callable[[], Awaitable[object]],
    ) -> dict[str, Any] | None:
        """Call one optional derivative endpoint, recording failures instead of hiding them."""
        try:
            raw_obj = await call()
            if not isinstance(raw_obj, dict):
                raise ProviderError(
                    self.name,
                    f"{method_name} returned {type(raw_obj).__name__}, expected an object",
                )
            return cast("dict[str, Any]", raw_obj)
        except Exception as exc:
            self.ctx.note_error(self.name, Capability.DERIVATIVES, exc)
            self.ctx.note_missing(
                f"derivatives.{exchange_id}.{field_name}",
                f"{method_name} failed: {type(exc).__name__}",
            )
            return None

    async def _fetch_derivs_one(
        self, exchange_id: str, asset: ResolvedAsset
    ) -> DerivativesData | None:
        market = self._deriv_for(asset, exchange_id)
        if market is None:
            return None
        exchange = await self._load_markets(exchange_id)
        if not self._supports(exchange, "swap") and not self._supports(exchange, "future"):
            raise UnsupportedCapability(f"{exchange_id} has no derivative markets")

        funding: float | None = None
        funding_interval: float | None = None
        oi_contracts: float | None = None
        mark: float | None = None
        index: float | None = None
        timestamp = None
        used: list[str] = []
        failed = False

        if self._supports(exchange, "fetchFundingRate"):
            raw = await self._deriv_subcap(
                exchange_id,
                "funding_rate",
                "fetchFundingRate",
                lambda: exchange.fetch_funding_rate(market.symbol),
            )
            if raw is None:
                failed = True
            else:
                funding = finite(raw.get("fundingRate"))
                funding_interval = _funding_interval_hours(raw)
                timestamp = epoch_ms_to_utc(raw.get("timestamp")) or timestamp
                used.append("fetchFundingRate")

        if self._supports(exchange, "fetchOpenInterest"):
            raw = await self._deriv_subcap(
                exchange_id,
                "open_interest",
                "fetchOpenInterest",
                lambda: exchange.fetch_open_interest(market.symbol),
            )
            if raw is None:
                failed = True
            else:
                oi_contracts = finite(raw.get("openInterestAmount"))
                if oi_contracts is None:
                    oi_contracts = finite(raw.get("openInterest"))
                timestamp = epoch_ms_to_utc(raw.get("timestamp")) or timestamp
                used.append("fetchOpenInterest")

        if self._supports(exchange, "fetchMarkPrice"):
            raw = await self._deriv_subcap(
                exchange_id,
                "mark_price",
                "fetchMarkPrice",
                lambda: exchange.fetch_mark_price(market.symbol),
            )
            if raw is None:
                failed = True
            else:
                mark = finite(raw.get("markPrice"))
                timestamp = epoch_ms_to_utc(raw.get("timestamp")) or timestamp
                used.append("fetchMarkPrice")

        if self._supports(exchange, "fetchIndexPrice"):
            raw = await self._deriv_subcap(
                exchange_id,
                "index_price",
                "fetchIndexPrice",
                lambda: exchange.fetch_index_price(market.symbol),
            )
            if raw is None:
                failed = True
            else:
                index = finite(raw.get("indexPrice"))
                timestamp = epoch_ms_to_utc(raw.get("timestamp")) or timestamp
                used.append("fetchIndexPrice")

        if not any(x is not None for x in (funding, oi_contracts, mark, index)):
            if failed:
                return None
            raise UnsupportedCapability(
                f"{exchange_id} exposes no genuinely-supported derivative sub-capability "
                "(emulated ccxt methods are excluded as fabricated data)"
            )
        for key in ("fetchFundingRate", "fetchOpenInterest", "fetchMarkPrice", "fetchIndexPrice"):
            if not self._supports(exchange, key):
                self.ctx.note_missing(
                    f"derivatives.{exchange_id}.{_CAP_FIELD[key]}",
                    f"{exchange_id} does not implement {key} "
                    "(ccxt reports it as emulated, i.e. a synthetic value)",
                )

        prov = provenance_for(
            source=f"ccxt:{exchange_id}:derivatives",
            capability=Capability.DERIVATIVES,
            exchange_timestamp=timestamp,
            url=_exchange_url(exchange),
            notes=(f"used={used}", *self._quote_note(market)),
        )
        self.ctx.record(f"derivatives:{exchange_id}", prov)

        # For the linear markets we select, contractSize counts base units, so notional
        # converts directly. An inverse market is never selected by _rank_markets, but we
        # still guard: if contractSize looks like a fiat amount (>= 1000) we decline to
        # convert rather than emit a number with the wrong unit.
        contract_size = finite(exchange.markets.get(market.symbol, {}).get("contractSize")) or 1.0
        if contract_size >= 1000:
            self.ctx.note_missing(
                f"derivatives.{exchange_id}.open_interest_base",
                f"contractSize={contract_size} indicates an inverse contract; "
                "not converted to avoid a wrong-unit figure",
            )
            oi_base = None
            oi_quote_value = oi_contracts * contract_size if oi_contracts is not None else None
        else:
            oi_base = oi_contracts * contract_size if oi_contracts is not None else None
            oi_quote_value = (
                oi_base * mark if oi_base is not None and mark is not None else None
            )
        return DerivativesData(
            exchange=exchange_id,
            symbol=market.symbol,
            quote_currency=market.quote_currency,
            contract_type=market.kind,
            funding_rate=funding,
            funding_rate_pct=funding * 100 if funding is not None else None,
            funding_interval_hours=funding_interval,
            open_interest_contracts=oi_contracts,
            open_interest_base=oi_base,
            open_interest_quote=oi_quote_value,
            mark_price=mark,
            index_price=index,
            timestamp=timestamp,
            provenance=prov,
        )


__all__ = ["DEPTH_BANDS", "CcxtProvider", "_parse_interval"]
