"""Human and pipeline presentation for deep-history results."""

from __future__ import annotations

from typing import Any

from .models import HistoryCoverage, HistoryResult
from .render_common import (
    NA,
    fmt_compact,
    fmt_number,
    fmt_pct,
    fmt_price,
    fmt_time,
    plural,
    provenance_table,
    quality_block,
    render_section_blocks,
    table,
    validate_sections,
)

#: Section names accepted by :func:`render_history_report` and its markdown form.
_HISTORY_SECTIONS = (
    "summary",
    "sources",
    "consensus",
    "derivatives",
    "quality",
    "provenance",
)


def coverage_text(coverage: HistoryCoverage | None) -> str:
    """A compact completeness verdict: ``complete``, ``truncated``, ``2 gap(s)`` …"""
    if coverage is None:
        return NA
    bits: list[str] = ["complete" if coverage.complete else "incomplete"]
    if coverage.truncated:
        bits.append("truncated")
    if coverage.gaps:
        bits.append(f"{len(coverage.gaps)} gap(s)")
    if coverage.missing:
        bits.append(f"{coverage.missing} missing")
    return ", ".join(bits)


def history_summary_block(result: HistoryResult, *, indent: str = "") -> str:
    """Headline for a history result: window, available span, consensus, coverage."""
    request = result.request
    first, last = result.available_range()
    lines = [
        f"{result.identity.symbol}  {result.identity.name or NA}"
        f"  ({result.identity.coingecko_id or 'unresolved'})",
        f"timeframe    {request.timeframe}",
        f"requested    {fmt_time(request.start)} .. {fmt_time(request.end)}"
        + (f"  limit {request.limit}" if request.limit is not None else ""),
        f"available    {fmt_time(first)} .. {fmt_time(last)}",
    ]
    consensus = result.consensus
    if consensus is not None:
        lines.append(
            f"consensus    {consensus.method}(n={len(consensus.inputs)})"
            f"  {plural(len(consensus.candles), 'candle')}"
        )
        lines.append(f"coverage     {coverage_text(consensus.coverage)}")
    else:
        lines.append("consensus    -  (no OHLCV source answered)")
    metadata = result.asset_metadata
    if metadata is not None:
        cap = fmt_compact(metadata.market_cap)
        fdv = fmt_compact(metadata.fdv)
        when = fmt_time(metadata.as_of) if metadata.as_of is not None else NA
        lines.append(f"market cap   {cap}  fdv {fdv}  as of {when}")
    series_line = (
        f"series       {plural(len(result.series), 'source')}:"
        f" {len(result.ohlcv_series)} ohlcv, {len(result.reference_series)} price"
    )
    if result.derivative_series:
        series_line += f", {len(result.derivative_series)} derivatives"
    lines.append(series_line)
    if result.venue_coverage:
        lines.append(
            f"venues       {len(result.venue_coverage)} source(s): "
            + ", ".join(
                f"{v.source}={v.candles}" + ("*" if v.in_consensus else "")
                for v in result.venue_coverage
            )
        )
    errors = len(result.data_quality.errors)
    lines.append(f"quality      {'no errors' if errors == 0 else plural(errors, 'error')}")
    return "\n".join(indent + line for line in lines)


def history_sources_table(result: HistoryResult, *, indent: str = "") -> str:
    """One row per source: what it returned and how complete it is."""
    headers = ["source", "kind", "candles", "first", "last", "coverage", "calls", "note"]
    rows: list[list[str]] = []
    for series in result.series:
        coverage = series.coverage
        rows.append(
            [
                series.source,
                series.kind,
                str(len(series.candles)),
                fmt_time(coverage.first if coverage else None),
                fmt_time(coverage.last if coverage else None),
                coverage_text(coverage),
                str(coverage.calls) if coverage else NA,
                (coverage.note or "") if coverage else "",
            ]
        )
    return table(headers, rows, indent=indent)


def history_consensus_table(
    result: HistoryResult, *, head: int = 3, tail: int = 3, indent: str = ""
) -> str:
    """A windowed view of the consensus — first and last few intervals, not thousands."""
    if result.consensus is None or not result.consensus.candles:
        return f"{indent}(no consensus series)"
    candles = result.consensus.candles
    headers = ["timestamp", "close", "n", "sources", "spread%"]
    rows = [
        [fmt_time(c.timestamp), fmt_price(c.close), str(c.n), ",".join(c.sources),
         fmt_pct(c.spread_pct)]
        for c in candles
    ]
    if len(rows) > head + tail:
        rows = [
            *rows[:head],
            ["...", f"({len(candles)} intervals)", "", "", ""],
            *rows[-tail:],
        ]
    body = table(headers, rows, indent=indent)
    worst = max(
        (c.spread_pct for c in candles if c.spread_pct is not None), default=None
    )
    if worst is not None:
        body += f"\n{indent}widest cross-source spread: {fmt_pct(worst, signed=False)}"
    return body


def _format_derivative_value(kind: str, value: float | None) -> str:
    if value is None:
        return NA
    if kind == "funding_rate":
        return fmt_pct(value * 100.0, digits=4)
    suffix = {
        "funding_interval_hours": "h",
        "open_interest_contracts": " contracts",
        "open_interest_base": " base",
        "open_interest_quote": " quote",
    }[kind]
    if kind == "funding_interval_hours":
        return f"{fmt_number(value, digits=2)}{suffix}"
    return f"{fmt_compact(value)}{suffix}"


def history_derivatives_table(result: HistoryResult, *, indent: str = "") -> str:
    """Latest value and span of each derivatives-history series."""
    series = result.derivative_series
    if not series:
        return f"{indent}(no derivatives history)"
    headers = ["source", "kind", "points", "from", "to", "latest"]
    rows: list[list[str]] = []
    for item in series:
        candles = item.candles
        first = min(candles, key=lambda candle: candle.timestamp) if candles else None
        latest = max(candles, key=lambda candle: candle.timestamp) if candles else None
        rows.append(
            [
                item.source,
                item.kind,
                str(len(candles)),
                fmt_time(first.timestamp if first else None),
                fmt_time(latest.timestamp if latest else None),
                _format_derivative_value(item.kind, latest.close if latest else None),
            ]
        )
    return table(headers, rows, indent=indent)


def render_history_report(
    result: HistoryResult,
    *,
    sections: tuple[str, ...] | None = None,
    indent: str = "",
) -> str:
    """A complete human-readable history report."""
    if sections is None:
        sections = (
            ("summary", "sources", "consensus", "derivatives", "quality", "provenance")
            if result.request.include_derivatives or result.derivative_series
            else ("summary", "sources", "consensus", "quality", "provenance")
        )
    validate_sections(sections, _HISTORY_SECTIONS)
    builders: dict[str, Any] = {
        "summary": lambda: history_summary_block(result, indent=indent),
        "sources": lambda: history_sources_table(result, indent=indent),
        "consensus": lambda: history_consensus_table(result, indent=indent),
        "derivatives": lambda: history_derivatives_table(result, indent=indent),
        "quality": lambda: quality_block(result, indent=indent),
        "provenance": lambda: provenance_table(result, indent=indent),
    }
    titles = {
        "summary": "HISTORY",
        "sources": "SOURCES",
        "consensus": "CONSENSUS",
        "derivatives": "DERIVATIVES",
        "quality": "DATA QUALITY",
        "provenance": "PROVENANCE",
    }
    return render_section_blocks(sections, titles, builders, indent=indent)


def render_history_markdown(
    result: HistoryResult, *, sections: tuple[str, ...] | None = None
) -> str:
    """The history report as a fenced markdown document."""
    wanted = sections or (
        ("summary", "sources", "consensus", "derivatives", "quality")
        if result.request.include_derivatives or result.derivative_series
        else ("summary", "sources", "consensus", "quality")
    )
    body = render_history_report(result, sections=wanted)
    title = (
        f"# {result.identity.symbol} history ({result.request.timeframe}) "
        f"({result.generated_at.isoformat()})"
    )
    return f"{title}\n\n```\n{body}\n```"


def history_to_records(result: HistoryResult) -> dict[str, list[dict[str, Any]]]:
    """Normalised row lists for history — the analogue of :func:`to_records`."""
    return result.to_records()


def history_flat_metrics(result: HistoryResult) -> dict[str, Any]:
    """One flat row per history request, for a pipeline.

    Reports completeness explicitly (``complete``/``truncated``/``missing``) so a
    downstream job can reject a short series without re-reading the coverage objects.
    """
    consensus = result.consensus
    coverage = consensus.coverage if consensus else None
    first, last = result.available_range()
    return {
        "symbol": result.identity.symbol,
        "name": result.identity.name,
        "coingecko_id": result.identity.coingecko_id,
        "timeframe": result.request.timeframe,
        "requested_start": result.request.start,
        "requested_end": result.request.end,
        "limit": result.request.limit,
        "series_count": len(result.series),
        "ohlcv_series_count": len(result.ohlcv_series),
        "reference_series_count": len(result.reference_series),
        "consensus_method": consensus.method if consensus else None,
        "consensus_inputs": len(consensus.inputs) if consensus else 0,
        "consensus_candles": len(consensus.candles) if consensus else 0,
        "consensus_low_confidence": consensus.low_confidence if consensus else None,
        "first_candle": first,
        "last_candle": last,
        "coverage_complete": coverage.complete if coverage else None,
        "coverage_truncated": coverage.truncated if coverage else None,
        "coverage_missing": coverage.missing if coverage else None,
        "sources": ",".join(s.source for s in result.series),
        "venue_coverage": ",".join(
            f"{v.source}:{v.candles}" for v in result.venue_coverage
        ),
        "market_cap": result.market_cap,
        "fdv": result.fdv,
        "market_cap_as_of": result.asset_metadata.as_of if result.asset_metadata else None,
        "error_count": len(result.data_quality.errors),
        "missing_count": len(result.data_quality.missing),
        "discrepancy_count": len(result.data_quality.discrepancies),
        "status": result.data_quality.status,
        "usable": result.data_quality.usable,
        "degraded": result.data_quality.degraded,
        "generated_at": result.generated_at,
    }


__all__ = [
    "coverage_text",
    "history_consensus_table",
    "history_derivatives_table",
    "history_flat_metrics",
    "history_sources_table",
    "history_summary_block",
    "history_to_records",
    "render_history_markdown",
    "render_history_report",
]
