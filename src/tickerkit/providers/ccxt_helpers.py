"""Parsing, ranking and pagination helpers for the ccxt provider.

Kept separate from the provider class so the adapter's orchestration and the pure
record-normalisation logic each have one unit to own. Public/private names used by the
provider and its tests are re-exported from :mod:`tickerkit.providers.ccxt_provider`.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any, cast

from ..models import HistoryCandle, as_utc, finite
from ..normalise import bar_issues, epoch_ms_to_utc
from ..resolve import MarketRef

#: Quote currencies preferred when an exchange lists several *acceptable* pairs. Markets
#: in EUR/GBP/BTC are filtered out before ranking (see ``_scan_exchange``): selecting one
#: would mean reporting a foreign-currency number as the target quote.
_QUOTE_PREFERENCE: tuple[str, ...] = ("USD", "USDT", "USDC", "DAI", "FDUSD")

#: Quote preference for perpetuals.
#:
#: Linear, USDT-margined contracts are preferred over inverse (USD:BTC) perps even when
#: the snapshot's quote currency is USD: a linear contract's ``contractSize`` is the base
#: amount, so open interest converts unambiguously, whereas an inverse contract's
#: ``contractSize`` is the *settled* fiat value and would need the inverse conversion.
_PERP_QUOTE_PREFERENCE: tuple[str, ...] = ("USDT", "USDC", "USD", "BTC")


def _exchange_url(exchange: Any) -> str | None:
    """Best-effort API base URL for provenance.

    ccxt 4.x exposes ``exchange.urls`` as a nested dict (``{"api": {"public": ...}}``)
    and has no flat ``url`` attribute.
    """
    urls: Any = getattr(exchange, "urls", None)
    if not isinstance(urls, dict):
        return None
    entries = cast("dict[object, object]", urls)
    api = entries.get("api")
    if isinstance(api, dict):
        api_entries = cast("dict[object, object]", api)
        for key in ("public", "private"):
            value = api_entries.get(key)
            if isinstance(value, str) and value:
                return value
    return None


_INTERVAL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([mhd])\s*$", re.IGNORECASE)


def _parse_interval(value: object) -> float | None:
    """Parse a funding interval into hours.

    ccxt normalises ``fetchFundingRate`` to a string such as ``"8h"`` / ``"4h"``; raw
    exchange payloads sometimes use minutes or milliseconds instead. Numeric values are
    only trusted when their unit is unambiguous.
    """
    if isinstance(value, str):
        match = _INTERVAL_RE.match(value)
        if match is None:
            return None
        amount = finite(match.group(1))
        if amount is None or amount <= 0:
            return None
        unit = match.group(2).lower()
        if unit == "m":
            return amount / 60.0
        if unit == "d":
            return amount * 24.0
        return amount
    if isinstance(value, int | float) and not isinstance(value, bool):
        number = finite(value)
        if number is None or number <= 0:
            return None
        if number > 24 * 60:  # above a day in minutes: clearly milliseconds
            return number / 3_600_000.0
        if number <= 24:  # hours
            return number
        return number / 60.0  # minutes
    return None


def _funding_interval_hours(raw: dict[str, Any]) -> float | None:
    """Prefer ccxt's unified ``interval`` string over raw exchange units."""
    parsed = _parse_interval(raw.get("interval"))
    if parsed is not None:
        return parsed
    info = raw.get("info")
    if isinstance(info, dict):
        entries = cast("dict[str, Any]", info)
        for key in (
            "interval",
            "fundingIntervalHours",
            "fundingInterval",
            "funding_interval_hours",
        ):
            parsed = _parse_interval(entries.get(key))
            if parsed is not None:
                return parsed
    for key in ("fundingIntervalHours", "fundingInterval", "funding_interval_hours"):
        parsed = _parse_interval(raw.get(key))
        if parsed is not None:
            return parsed
    return None


def _rank_markets(
    candidates: list[MarketRef], derivatives: bool, quote: str
) -> list[MarketRef]:
    """Order candidate markets best-first.

    Perpetuals beat dated futures (a dated future's price converges to spot and its
    funding/OI are not the perp market's), then the preferred quote currency, then the
    symbol — so selection is deterministic rather than dependent on dict ordering.
    """
    preferences = _PERP_QUOTE_PREFERENCE if derivatives else _QUOTE_PREFERENCE

    def rank(ref: MarketRef) -> tuple[int, int, str]:
        # swap (perpetual) first, then future, then anything else.
        kind_rank = {"swap": 0, "future": 1}.get(ref.kind, 2)
        quote_rank = len(preferences)
        normalised = ref.quote_currency.upper()
        if not derivatives and normalised == quote.upper():
            # Spot: an exact quote-currency match is always the best choice.
            quote_rank = -1
        elif normalised in preferences:
            quote_rank = preferences.index(normalised)
        return (kind_rank, quote_rank, ref.symbol)

    return sorted(candidates, key=rank)


def _prefer_quote(
    refs: tuple[MarketRef, ...],
    quote: str,
    equivalents: frozenset[str] = frozenset(),
) -> MarketRef | None:
    """Choose the best market whose quote may stand in for ``quote``.

    Exact matches always win. A configured fiat-equivalent stablecoin is accepted next;
    anything else returns ``None`` rather than silently relabelling a foreign-currency
    price. Pass ``equivalents`` from ``Config`` (only meaningful when the target is USD).
    """
    if not refs:
        return None
    upper_quote = quote.upper()
    for candidate in refs:
        if candidate.quote_currency.upper() == upper_quote:
            return candidate
    allowed = {q.upper() for q in equivalents}
    if not allowed:
        return None
    for preferred in _QUOTE_PREFERENCE:
        if preferred not in allowed:
            continue
        for candidate in refs:
            if candidate.quote_currency.upper() == preferred:
                return candidate
    # A user-configured stablecoin need not appear in the built-in preference list;
    # any quote the config declares equivalent is acceptable rather than dropped.
    for candidate in refs:
        if candidate.quote_currency.upper() in allowed:
            return candidate
    return None


# --------------------------------------------------------------------------- history

#: Candles requested per call when a venue does not advertise its own ceiling.
_DEFAULT_OHLCV_PAGE = 1000

#: ``async (since_ms, limit) -> rows`` — the shape :func:`_paginate_ohlcv` walks.
OHLCVFetcher = Callable[[int | None, int], Awaitable[list[list[float]]]]


def _binance_raw_fetcher(exchange: Any, symbol: str, timeframe: str) -> OHLCVFetcher | None:
    """Raw spot Binance klines, which carry quote volume and trade count.

    ccxt's unified ``fetch_ohlcv`` drops both columns. Returning ``None`` keeps the
    unified method for every other market/exchange.
    """
    if getattr(exchange, "id", None) != "binance":
        return None
    markets = getattr(exchange, "markets", None)
    if not isinstance(markets, dict):
        return None
    market = cast("dict[object, object]", markets).get(symbol)
    if not isinstance(market, dict):
        return None
    meta = cast("dict[str, Any]", market)
    if any(
        meta.get(flag)
        for flag in ("swap", "future", "option", "linear", "inverse")
    ):
        return None
    market_id = meta.get("id")
    raw_candidate = getattr(exchange, "publicGetKlines", None)
    if not isinstance(market_id, str) or not market_id or not callable(raw_candidate):
        return None
    raw_method = cast("Callable[[dict[str, Any]], Awaitable[object]]", raw_candidate)

    timeframes = getattr(exchange, "timeframes", None)
    interval = timeframe
    if isinstance(timeframes, dict):
        mapped = cast("dict[object, object]", timeframes).get(timeframe)
        if isinstance(mapped, str) and mapped:
            interval = mapped

    async def fetch(since: int | None, limit: int) -> list[list[float]]:
        params: dict[str, Any] = {
            "symbol": market_id,
            "interval": interval,
            "limit": limit,
        }
        if since is not None:
            params["startTime"] = since
        rows_obj = await raw_method(params)
        if not isinstance(rows_obj, list):
            return []
        return cast("list[list[float]]", rows_obj)

    return fetch


def _ohlcv_fetcher(exchange: Any, symbol: str, timeframe: str) -> OHLCVFetcher:
    """Bind a ccxt exchange's ``fetch_ohlcv`` (or raw Binance klines) to the pager."""
    raw = _binance_raw_fetcher(exchange, symbol, timeframe)
    if raw is not None:
        return raw

    async def fetch(since: int | None, limit: int) -> list[list[float]]:
        rows = await exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        return cast("list[list[float]]", rows)

    return fetch


async def _paginate_ohlcv(
    fetch: OHLCVFetcher,
    *,
    interval_ms: int,
    start_ms: int,
    end_ms: int,
    page_limit: int,
    max_calls: int,
) -> tuple[list[list[float]], int, bool]:
    """Walk ``fetch`` forward from ``start_ms`` until ``end_ms`` or ``max_calls``.

    Returns ``(rows, calls, truncated)``. Rows are deduplicated by timestamp; the walk
    advances by ``interval_ms`` past the newest candle seen, which is what every ccxt
    exchange expects. ``truncated`` is true only when the loop stopped *because it ran out
    of calls*, which is the caller's cue that the window is not fully covered.
    """
    rows: list[list[float]] = []
    seen: set[int] = set()
    calls = 0
    truncated = False
    cursor: int | None = start_ms
    while calls < max_calls:
        page_obj = cast("object", await fetch(cursor, page_limit))
        calls += 1
        if not isinstance(page_obj, list) or not page_obj:
            break
        page = cast("list[object]", page_obj)
        newest: int | None = None
        added = False
        for row_obj in page:
            if not isinstance(row_obj, list):
                continue
            row = cast("list[float]", row_obj)
            if len(row) < 6:
                continue
            raw_ts = finite(row[0])
            if raw_ts is None:
                continue
            timestamp = int(raw_ts)
            newest = timestamp if newest is None else max(newest, timestamp)
            if timestamp not in seen:
                seen.add(timestamp)
                rows.append(row)
                added = True
        if not added or newest is None:
            break  # the venue returned no progress; stop rather than spin
        next_cursor = newest + interval_ms
        if next_cursor > end_ms:
            break
        cursor = next_cursor
    else:
        truncated = True
    return rows, calls, truncated


def _valid_ohlcv_row(
    row: object,
) -> tuple[datetime, float, float, float, float, float] | None:
    """Parse one ccxt OHLCV row, or ``None`` when it is malformed."""
    if not isinstance(row, (list, tuple)):
        return None
    entries = cast("Sequence[object]", row)
    if len(entries) < 6:
        return None
    ts = epoch_ms_to_utc(entries[0])
    o, h, low_, c, v = (finite(x) for x in entries[1:6])
    if ts is None or o is None or h is None or low_ is None or c is None or v is None:
        return None
    if bar_issues(open=o, high=h, low=low_, close=c, volume=v):
        return None
    return ts, o, h, low_, c, v


def _bounded_taker_buy(
    raw: object | None, total: float | None
) -> tuple[float | None, bool]:
    """Parse a taker-buy volume and verify it is within the bar's total volume."""
    if raw is None or raw == "":
        return None, True
    value = finite(raw)
    if value is None or value < 0 or total is None or value > total:
        return None, False
    return value, True


def _row_extras(
    entries: Sequence[object],
    volume: float,
) -> tuple[
    float | None,
    int | None,
    float | None,
    float | None,
    float | None,
    float | None,
    bool,
]:
    """Read optional quote volume, trade count and taker flows from extended/raw rows.

    Eight-column rows put quote volume/trade count at indexes 6/7; raw Binance klines
    have a close-time column at 6 and put quote volume/trade count at 7/8, followed by
    taker-buy base and quote volume at 9/10. Taker-sell volume is the bounded remainder
    of the bar's total volume.
    """
    quote_raw: object | None = None
    count_raw: object | None = None
    taker_buy_base_raw: object | None = None
    taker_buy_quote_raw: object | None = None
    if len(entries) >= 9:
        quote_raw, count_raw = entries[7], entries[8]
        if len(entries) >= 11:
            taker_buy_base_raw, taker_buy_quote_raw = entries[9], entries[10]
    elif len(entries) == 8:
        quote_raw, count_raw = entries[6], entries[7]
    else:
        return None, None, None, None, None, None, True

    quote_volume: float | None = None
    if quote_raw is not None and quote_raw != "":
        quote_volume = finite(quote_raw)
        if quote_volume is None or quote_volume < 0:
            return None, None, None, None, None, None, False

    trade_count: int | None = None
    if count_raw is not None and count_raw != "":
        number = finite(count_raw)
        if number is None or number < 0 or not number.is_integer():
            return None, None, None, None, None, None, False
        trade_count = int(number)

    taker_buy_volume, base_ok = _bounded_taker_buy(taker_buy_base_raw, volume)
    if not base_ok:
        return None, None, None, None, None, None, False
    taker_buy_quote_volume, quote_ok = _bounded_taker_buy(
        taker_buy_quote_raw, quote_volume
    )
    if not quote_ok:
        return None, None, None, None, None, None, False

    taker_sell_volume = (
        volume - taker_buy_volume if taker_buy_volume is not None else None
    )
    taker_sell_quote_volume = (
        quote_volume - taker_buy_quote_volume
        if quote_volume is not None and taker_buy_quote_volume is not None
        else None
    )
    return (
        quote_volume,
        trade_count,
        taker_buy_volume,
        taker_sell_volume,
        taker_buy_quote_volume,
        taker_sell_quote_volume,
        True,
    )


def _candles_from_rows(raw: Sequence[object]) -> tuple[list[HistoryCandle], int]:
    """Convert ccxt ``[[ts, o, h, l, c, v], ...]`` rows into valid history candles.

    Returns ``(candles, dropped)``; a row that is short, non-numeric, or violates the
    OHLC arithmetic (``high < low``, close outside the range, negative volume) is
    dropped and counted so the caller can report it.
    """
    out: list[HistoryCandle] = []
    dropped = 0
    for row in raw:
        parsed = _valid_ohlcv_row(row)
        if parsed is None:
            dropped += 1
            continue
        entries = cast("Sequence[object]", row)
        (
            quote_volume,
            trade_count,
            taker_buy_volume,
            taker_sell_volume,
            taker_buy_quote_volume,
            taker_sell_quote_volume,
            extras_ok,
        ) = _row_extras(entries, parsed[5])
        if not extras_ok:
            dropped += 1
            continue
        ts, o, h, low_, c, v = parsed
        out.append(
            HistoryCandle(
                timestamp=ts,
                close=c,
                open=o,
                high=h,
                low=low_,
                volume=v,
                quote_volume=quote_volume,
                trade_count=trade_count,
                taker_buy_volume=taker_buy_volume,
                taker_sell_volume=taker_sell_volume,
                taker_buy_quote_volume=taker_buy_quote_volume,
                taker_sell_quote_volume=taker_sell_quote_volume,
            )
        )
    return out, dropped


def _exchange_max_limit(exchange: Any) -> int:
    """A venue's advertised per-request candle ceiling, defaulting to 1000."""
    options = getattr(exchange, "options", None)
    if isinstance(options, dict):
        entry = cast("dict[str, Any]", options).get("fetchOHLCV")
        if isinstance(entry, dict):
            limit = cast("dict[str, Any]", entry).get("maxLimit")
            if isinstance(limit, int) and limit > 0:
                return limit
    return _DEFAULT_OHLCV_PAGE


def _epoch_ms(value: Any) -> int | None:
    """Aware-UTC datetime to epoch milliseconds, or ``None``."""
    return int(as_utc(value).timestamp() * 1000) if value is not None else None


RecordFetcher = Callable[[int | None, int], Awaitable[list[dict[str, Any]]]]


async def _paginate_records(
    fetch: RecordFetcher,
    *,
    start_ms: int,
    end_ms: int,
    page_limit: int,
    max_calls: int,
    step_ms: int,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Walk a timestamped-record endpoint forward from ``start_ms`` until ``end_ms``.

    Mirrors :func:`_paginate_ohlcv`, but for ccxt's funding-rate/open-interest history
    rows (dicts with a millisecond ``timestamp``). Returns ``(rows, calls, truncated)``;
    ``truncated`` is true only when the call ceiling stopped the walk before the window
    was covered. A venue that ignores ``since`` and repeats the same page stops cleanly.
    """
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    calls = 0
    truncated = False
    cursor: int | None = start_ms
    while calls < max_calls:
        page_obj = cast("object", await fetch(cursor, page_limit))
        calls += 1
        if not isinstance(page_obj, list) or not page_obj:
            break
        page = cast("list[object]", page_obj)
        newest: int | None = None
        added = False
        for row_obj in page:
            if not isinstance(row_obj, dict):
                continue
            record = cast("dict[str, Any]", row_obj)
            timestamp = _record_timestamp_ms(record)
            if timestamp is None:
                continue
            newest = timestamp if newest is None else max(newest, timestamp)
            if timestamp not in seen:
                seen.add(timestamp)
                rows.append(record)
                added = True
        if not added or newest is None:
            break
        next_cursor = newest + max(1, step_ms)
        if next_cursor > end_ms:
            break
        cursor = next_cursor
    else:
        truncated = True
    return rows, calls, truncated


def _record_rows(raw: object) -> list[dict[str, Any]]:
    """The dict elements of an untrusted ccxt record page."""
    if not isinstance(raw, list):
        return []
    return [
        cast("dict[str, Any]", item)
        for item in cast("list[object]", raw)
        if isinstance(item, dict)
    ]


def _record_timestamp_ms(record: object) -> int | None:
    """Millisecond timestamp from a ccxt unified record, falling back to raw ``info``."""
    if not isinstance(record, dict):
        return None
    entries = cast("dict[str, Any]", record)
    parsed = _ms_value(entries.get("timestamp"))
    if parsed is not None:
        return parsed
    info = entries.get("info")
    if isinstance(info, dict):
        info_entries = cast("dict[str, Any]", info)
        for key in ("fundingTime", "timestamp", "time"):
            parsed = _ms_value(info_entries.get(key))
            if parsed is not None:
                return parsed
    return None


def _ms_value(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    number = finite(value)
    return int(number) if number is not None else None


def _record_timestamp(record: object) -> datetime | None:
    timestamp = _record_timestamp_ms(record)
    return epoch_ms_to_utc(timestamp) if timestamp is not None else None


def _deriv_page_limit(
    exchange: Any,
    key: str,
    default: int,
    *,
    request_limit: int | None = None,
) -> int:
    """Per-page ceiling advertised under ``exchange.options[key]['maxLimit']``."""
    limit = default
    options = getattr(exchange, "options", None)
    if isinstance(options, dict):
        entry = cast("dict[str, Any]", options).get(key)
        if isinstance(entry, dict):
            advertised = cast("dict[str, Any]", entry).get("maxLimit")
            if isinstance(advertised, int) and advertised > 0:
                limit = advertised
    if request_limit is not None and request_limit > 0:
        limit = min(limit, request_limit)
    return limit


__all__ = [
    "_DEFAULT_OHLCV_PAGE",
    "_PERP_QUOTE_PREFERENCE",
    "_QUOTE_PREFERENCE",
    "OHLCVFetcher",
    "RecordFetcher",
    "_candles_from_rows",
    "_deriv_page_limit",
    "_epoch_ms",
    "_exchange_max_limit",
    "_exchange_url",
    "_funding_interval_hours",
    "_ms_value",
    "_ohlcv_fetcher",
    "_paginate_ohlcv",
    "_paginate_records",
    "_parse_interval",
    "_prefer_quote",
    "_rank_markets",
    "_record_rows",
    "_record_timestamp",
    "_record_timestamp_ms",
    "_valid_ohlcv_row",
]
