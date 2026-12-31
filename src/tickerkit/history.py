"""Deep-history consensus and cross-source checks.

The snapshot path answers "what is it worth right now?". This module answers "what did it
do, over this window, and can I trust the shape of the answer?":

* **Consensus** — where several exchanges returned bars for the same interval, the
  per-interval median close becomes the reference series.
* **Outlier trimming** — a venue whose closes deviate more than
  ``history_discrepancy_pct`` from the running median is dropped from the consensus and
  recorded, never silently averaged in.
* **Cross-source check** — close-only references (CoinGecko, DefiLlama) are compared with
  the consensus at the intervals they share, and the divergence is recorded.

Coverage accounting lives in :mod:`tickerkit.history_coverage` and is re-exported here
for compatibility.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

from .config import Config
from .history_coverage import (
    build_coverage,
    expected_intervals,
    find_gaps,
    floor_to_interval,
    interval_seconds,
    normalise_candles,
)
from .models import (
    ConsensusCandle,
    Discrepancy,
    HistoryCandle,
    HistoryConsensus,
    HistoryRequest,
    HistorySeries,
    as_utc,
)


def build_history_consensus(
    series: Sequence[HistorySeries], config: Config, request: HistoryRequest
) -> tuple[HistoryConsensus | None, tuple[Discrepancy, ...]]:
    """Merge OHLCV series into a per-interval median series.

    Returns the consensus (or ``None`` when no OHLCV source answered) and any discrepancies
    raised while building it. A single source still produces a consensus, so downstream
    code has one shape to read regardless of how many venues replied.
    """
    sources: list[HistorySeries] = []
    invalid_candles: dict[str, int] = {}
    for source in series:
        if source.kind != "ohlcv" or not source.candles:
            continue
        if not config.is_quote_equivalent(source.quote_currency):
            continue
        # A non-positive close is not a price. Keeping it in the median is how one bad
        # source used to halve a two-venue series (100 + 0 -> 50) with no warning, so it
        # is dropped per source and the drop is recorded.
        valid = tuple(candle for candle in source.candles if candle.close > 0)
        if len(valid) != len(source.candles):
            invalid_candles[source.source] = len(source.candles) - len(valid)
            source = replace(source, candles=valid)
        if valid:
            sources.append(source)

    invalid_discrepancies = tuple(
        Discrepancy(
            kind="history_invalid_candle",
            detail=(
                f"{name} returned {count} candle(s) with a non-positive close; "
                "they were dropped before consensus"
            ),
            left_source=name,
        )
        for name, count in sorted(invalid_candles.items())
    )
    if not sources:
        # No usable series remains, but the reason the candles were dropped is still a
        # data-quality fact; returning an empty discrepancy list would hide it.
        return None, invalid_discrepancies

    # Per-timestamp map of source name -> candle.
    by_ts: dict[datetime, dict[str, HistoryCandle]] = {}
    for source in sources:
        for candle in source.candles:
            by_ts.setdefault(as_utc(candle.timestamp), {})[source.source] = candle

    names = {s.source for s in sources}
    threshold = config.history_discrepancy_pct
    initial = {
        ts: statistics.median([c.close for c in members.values()])
        for ts, members in by_ts.items()
    }
    deviations = _deviations_from(initial, by_ts, names)

    keep = set(names)
    excluded: tuple[str, ...] = ()
    disputed = False
    method = "single_source" if len(sources) == 1 else "median"
    if len(sources) >= 3:
        # With three or more venues a large mean deviation is evidence about that venue,
        # not about the market; with two it is ambiguous, so nothing is dropped.
        candidates = {name for name, dev in deviations.items() if dev > threshold}
        survivors = names - candidates
        if candidates and survivors:
            keep, excluded = survivors, tuple(sorted(candidates))
            method = "median_outlier_trimmed"
        elif candidates and not survivors:
            # Every source looks anomalous relative to the median. There is no
            # defensible subset to trim to, so the median stands — but it must not be
            # presented as a clean consensus (the snapshot path does the same).
            disputed = True
            method = "median_disputed"

    candles: list[ConsensusCandle] = []
    for timestamp in sorted(by_ts):
        members = {name: candle for name, candle in by_ts[timestamp].items() if name in keep}
        if not members:
            continue
        closes = [c.close for c in members.values()]
        centre = statistics.median(closes)
        field_medians: dict[str, float | None] = {}
        field_coverage: dict[str, int] = {}
        field_dispersion_pct: dict[str, float | None] = {}
        for field_name in (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trade_count",
            "taker_buy_volume",
            "taker_sell_volume",
            "taker_buy_quote_volume",
            "taker_sell_quote_volume",
        ):
            present = [
                value
                for candle in members.values()
                if (value := getattr(candle, field_name)) is not None
            ]
            if field_name in {
                "quote_volume",
                "trade_count",
                "taker_buy_volume",
                "taker_sell_volume",
                "taker_buy_quote_volume",
                "taker_sell_quote_volume",
            } and not present:
                continue
            field_coverage[field_name] = len(present)
            med = _median(present)
            field_medians[field_name] = med
            field_dispersion_pct[field_name] = (
                (max(present) - min(present)) / med * 100.0
                if len(present) > 1 and med is not None and med > 0
                else None
            )
        trade_median = field_medians.get("trade_count")
        trade_count = round(trade_median) if trade_median is not None else None
        candles.append(
            ConsensusCandle(
                timestamp=timestamp,
                close=centre,
                open=field_medians["open"],
                high=field_medians["high"],
                low=field_medians["low"],
                volume=field_medians["volume"],
                sources=tuple(sorted(members)),
                n=len(members),
                spread_pct=field_dispersion_pct["close"],
                field_coverage=field_coverage,
                field_dispersion_pct=field_dispersion_pct,
                quote_volume=field_medians.get("quote_volume"),
                trade_count=trade_count,
                taker_buy_volume=field_medians.get("taker_buy_volume"),
                taker_sell_volume=field_medians.get("taker_sell_volume"),
                taker_buy_quote_volume=field_medians.get("taker_buy_quote_volume"),
                taker_sell_quote_volume=field_medians.get("taker_sell_quote_volume"),
            )
        )

    # Report deviations against the *final* consensus, so a number in the output matches
    # the series a reader can actually see.
    final = {c.timestamp: c.close for c in candles}
    deviations = _deviations_from(final, by_ts, names)

    discrepancies: list[Discrepancy] = list(invalid_discrepancies)
    discrepancies.extend(
        Discrepancy(
            kind="history_source_outlier",
            detail=(
                f"{name} deviates {deviations.get(name, 0.0):.2f}% from the history median "
                f"and was excluded (threshold {threshold}%)"
            ),
            left_source=name,
            right_source="history_median",
            deviation_pct=deviations.get(name),
        )
        for name in excluded
    )

    # A single surviving series cannot be cross-checked, and a set where every source
    # looked anomalous has no defensible trim — exactly as on the snapshot path, say so
    # rather than presenting the median as a clean consensus.
    low_confidence = disputed or len(keep) < 2
    if low_confidence and candles:
        if disputed:
            detail = (
                f"history consensus is disputed: all {len(keep)} OHLCV source(s) "
                f"deviate more than {threshold}% from the median, so no source could "
                "be safely trimmed"
            )
        else:
            detail = (
                f"history consensus rests on {len(keep)} OHLCV source(s) "
                f"({method}); it cannot be cross-checked"
            )
        discrepancies.append(
            Discrepancy(
                kind="history_consensus_low_confidence",
                detail=detail,
                left_source="history_set",
                right_source="history_median",
            )
        )

    consensus = HistoryConsensus(
        timeframe=request.timeframe,
        quote_currency=config.quote_currency,
        method=method,
        inputs=tuple(sorted(keep)),
        candles=tuple(candles),
        deviations_pct=deviations,
        coverage=build_coverage(
            [c.timestamp for c in candles],
            request,
            calls=sum(s.coverage.calls for s in sources if s.coverage),
            truncated=any(s.coverage.truncated for s in sources if s.coverage),
            note=f"median of {len(keep)} source(s)",
        ),
        low_confidence=low_confidence,
    )
    return consensus, tuple(discrepancies)


def cross_check_references(
    consensus: HistoryConsensus | None,
    references: Sequence[HistorySeries],
    threshold_pct: float,
) -> tuple[Discrepancy, ...]:
    """Compare close-only references with the consensus at shared intervals.

    This is the history analogue of comparing an aggregator price with the venue
    consensus: CoinGecko and DefiLlama never *build* the series, they *audit* it.
    """
    if consensus is None or not consensus.candles:
        return ()
    reference_close = {c.timestamp: c.close for c in consensus.candles}
    out: list[Discrepancy] = []
    for source in references:
        deviations: list[float] = []
        for candle in source.candles:
            centre = reference_close.get(as_utc(candle.timestamp))
            if centre is None or centre <= 0:
                continue
            deviations.append(abs(candle.close - centre) / centre * 100.0)
        if not deviations:
            continue
        mean_dev = sum(deviations) / len(deviations)
        if mean_dev <= threshold_pct:
            continue
        out.append(
            Discrepancy(
                kind="history_reference_vs_consensus",
                detail=(
                    f"{source.source} close deviates {mean_dev:.2f}% on average from the "
                    f"consensus over {len(deviations)} shared interval(s)"
                ),
                left_source=source.source,
                right_source=f"consensus({consensus.method})",
                deviation_pct=mean_dev,
            )
        )
    return tuple(out)


# --------------------------------------------------------------------------- internals


def _deviations_from(
    reference: dict[datetime, float],
    by_ts: dict[datetime, dict[str, HistoryCandle]],
    names: set[str],
) -> dict[str, float]:
    """Mean absolute percent deviation of each source's close from a reference series."""
    totals = dict.fromkeys(names, 0.0)
    counts = dict.fromkeys(names, 0)
    for timestamp, members in by_ts.items():
        centre = reference.get(timestamp)
        if centre is None or centre <= 0:
            continue
        for name, candle in members.items():
            if name not in totals:
                continue
            totals[name] += abs(candle.close - centre) / centre * 100.0
            counts[name] += 1
    return {name: (totals[name] / counts[name] if counts[name] else 0.0) for name in names}


def _median(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


__all__ = [
    "build_coverage",
    "build_history_consensus",
    "cross_check_references",
    "expected_intervals",
    "find_gaps",
    "floor_to_interval",
    "interval_seconds",
    "normalise_candles",
]
