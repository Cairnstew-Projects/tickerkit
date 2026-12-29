"""Coverage accounting for deep-history series.

A series must state the window it actually covers, the intervals it is missing and
whether a provider cap cut the walk short. Coverage is deliberately separate from
consensus: a source's own completeness does not depend on how many other sources agreed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise

from .models import (
    CandleGap,
    HistoryCandle,
    HistoryCoverage,
    HistoryRequest,
    as_utc,
)
from .normalise import TIMEFRAME_SECONDS


def interval_seconds(timeframe: str) -> int | None:
    """Seconds per interval for a ccxt timeframe, or ``None`` if unknown."""
    return TIMEFRAME_SECONDS.get(timeframe)


def floor_to_interval(moment: datetime, seconds: int) -> datetime:
    """Floor a timestamp onto its interval boundary (UTC).

    Sources disagree about alignment: exchange daily bars open at 00:00 UTC, but
    DefiLlama returns price points at roughly-24h offsets from whatever ``start`` was
    given. Flooring lets a price point be compared with a bar for the same day rather
    than landing beside it.
    """
    utc = as_utc(moment)
    epoch = int(utc.timestamp())
    return datetime.fromtimestamp(epoch - epoch % seconds, tz=UTC)


def find_gaps(timestamps: Sequence[datetime], interval: int) -> tuple[CandleGap, ...]:
    """Interior stretches where one or more expected intervals have no candle.

    Only gaps *between* candles are reported; a short tail or head is a coverage fact,
    not a gap, and is handled by :func:`build_coverage`.
    """
    if interval <= 0 or len(timestamps) < 2:
        return ()
    ordered = sorted(set(timestamps))
    gaps: list[CandleGap] = []
    tolerance = interval * 1.5
    for previous, current in pairwise(ordered):
        delta = (current - previous).total_seconds()
        if delta <= tolerance:
            continue
        missing = max(1, round(delta / interval) - 1)
        gaps.append(CandleGap(start=previous, end=current, missing=missing))
    return tuple(gaps)


def expected_intervals(request: HistoryRequest, interval: int | None) -> int | None:
    """Number of intervals a fully-populated requested window would contain."""
    if interval is None or interval <= 0:
        return None
    if request.start is None or request.end is None:
        return None
    # Count only interval timestamps that actually fall inside the request. A request
    # from 12:30 to 14:30 for hourly candles contains 13:00 and 14:00, not three hours;
    # the previous ``span // interval + 1`` counted the partial boundary as an interval.
    start = as_utc(request.start).timestamp()
    end = as_utc(request.end).timestamp()
    if end < start:
        return None
    first = math.ceil(start / interval) * interval
    last = math.floor(end / interval) * interval
    if last < first:
        return 0
    return int((last - first) // interval) + 1


def build_coverage(
    timestamps: Sequence[datetime],
    request: HistoryRequest,
    *,
    calls: int = 0,
    truncated: bool = False,
    note: str | None = None,
) -> HistoryCoverage:
    """Summarise how much of the requested window a series actually covers.

    ``complete`` is deliberately conservative: it is true only when the window is bounded
    and every interval in it is present, or (for an unbounded "give me as much as you
    have" request) when the walk was not cut short and left no interior gaps.
    """
    interval = interval_seconds(request.timeframe)
    ordered = sorted(set(map(as_utc, timestamps)))
    first = ordered[0] if ordered else None
    last = ordered[-1] if ordered else None
    gaps = find_gaps(ordered, interval) if interval else ()
    expected = expected_intervals(request, interval)

    missing: int | None = None
    if expected is not None:
        missing = max(0, expected - len(ordered))
    elif gaps:
        missing = sum(g.missing for g in gaps)

    bounded = request.start is not None or request.end is not None
    complete = False
    if first is not None and last is not None and not truncated:
        if interval is None:
            complete = not bounded and not gaps
        elif not bounded:
            complete = not gaps
        else:
            tolerance = timedelta(seconds=interval)
            start_ok = True
            end_ok = True
            if request.start is not None:
                start = as_utc(request.start)
                start_ok = start - tolerance <= first <= start + tolerance
            if request.end is not None:
                end = as_utc(request.end)
                end_ok = end - tolerance <= last <= end + tolerance
            complete = start_ok and end_ok and not gaps

    return HistoryCoverage(
        requested_start=request.start,
        requested_end=request.end,
        first=first,
        last=last,
        candles=len(ordered),
        expected=expected,
        missing=missing,
        gaps=gaps,
        truncated=truncated,
        calls=calls,
        complete=complete,
        note=note,
    )


def normalise_candles(
    candles: Sequence[HistoryCandle], request: HistoryRequest, *, align: bool = False
) -> tuple[HistoryCandle, ...]:
    """Sort, deduplicate (last write wins) and window-trim a set of candles.

    ``align`` floors timestamps onto the interval boundary, which is what a price-only
    source needs so its points line up with exchange bars. It is never applied to genuine
    OHLC bars, whose own alignment is authoritative.
    """
    interval = interval_seconds(request.timeframe)
    by_ts: dict[datetime, HistoryCandle] = {}
    for candle in candles:
        timestamp = as_utc(candle.timestamp)
        if align and interval:
            timestamp = floor_to_interval(timestamp, interval)
        if request.start is not None and timestamp < as_utc(request.start):
            continue
        if request.end is not None and timestamp > as_utc(request.end):
            continue
        by_ts[timestamp] = replace(candle, timestamp=timestamp)

    ordered = tuple(by_ts[ts] for ts in sorted(by_ts))
    if request.limit is not None and len(ordered) > request.limit:
        # Keep the most recent `limit` points; that is the conventional reading.
        ordered = ordered[-request.limit :]
    return ordered


__all__ = [
    "build_coverage",
    "expected_intervals",
    "find_gaps",
    "floor_to_interval",
    "interval_seconds",
    "normalise_candles",
]
