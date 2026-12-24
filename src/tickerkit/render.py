"""Clean, composable output functions.

Two audiences:

* **Humans** — aligned plain-text sections and tables. No pandas, no colour codes, so
  they paste cleanly into a terminal, a log, an issue or a code review.
* **Pipelines** — :func:`flat_metrics` returns one flat ``dict`` of scalars per asset
  (one row per asset, appendable straight into a DataFrame or a CSV), and
  :func:`to_records` returns normalised row lists for the tabular sections.

Every formatter degrades predictably: ``None`` renders as ``-`` (or ``n/a``), never as
``0`` or ``None``, so an absent value can never be mistaken for a real measurement.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from typing import Any

from .models import TickerSnapshot, jsonify
from .render_common import (
    NA,
    QualityCarrier,
    fmt_age,
    fmt_bps,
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
from .render_history import (
    _HISTORY_SECTIONS,
    coverage_text,
    history_consensus_table,
    history_flat_metrics,
    history_sources_table,
    history_summary_block,
    history_to_records,
    render_history_markdown,
    render_history_report,
)

# --------------------------------------------------------------------------- sections


def _flag(*, stale: bool = False, outlier: bool = False, excluded: bool = False) -> str:
    marks: list[str] = []
    if excluded:
        marks.append("EXCLUDED")
    elif outlier:
        marks.append("OUTLIER")
    if stale:
        marks.append("STALE")
    return ",".join(marks)


def summary_block(snap: TickerSnapshot, *, indent: str = "") -> str:
    """Headline: identity, consensus price, coverage counters, reconciliation method."""
    market = snap.market
    dq = snap.data_quality
    lines = [
        f"{snap.identity.symbol}  {snap.identity.name or NA}"
        f"  ({snap.identity.coingecko_id or 'unresolved'})",
        f"price        {fmt_price(market.price, market.quote_currency)}",
    ]
    if market.consensus_method:
        lines.append(f"consensus    {market.consensus_method}")
    if market.consensus_low_confidence:
        spread = (
            f" (venue spread {market.consensus_spread_pct:.2f}%)"
            if market.consensus_spread_pct is not None
            else ""
        )
        lines.append(f"confidence   LOW{spread}")
    if market.change_24h_pct is not None:
        lines.append(f"24h change   {fmt_pct(market.change_24h_pct)}")
    if market.market_cap is not None:
        lines.append(
            f"market cap   {fmt_compact(market.market_cap)}"
            f"   fdv {fmt_compact(market.fdv)}"
            f"   vol24h {fmt_compact(market.volume_24h)}"
        )
    if market.circulating_supply is not None:
        lines.append(
            f"supply       {fmt_compact(market.circulating_supply)} circulating"
            f"   max {fmt_compact(market.max_supply)}"
        )
    if market.ath is not None:
        lines.append(
            f"ath / atl    {fmt_compact(market.ath)} @ {fmt_time(market.ath_date, short=True)}"
            f"   /   {fmt_compact(market.atl)} @ {fmt_time(market.atl_date, short=True)}"
        )
    lines.append(
        f"coverage     {plural(len(snap.venues), 'venue')},"
        f" {plural(len(snap.orderbooks), 'book')},"
        f" {plural(len(snap.trades), 'trade')},"
        f" {plural(len(snap.ohlcv), 'ohlcv series', suffix='')},"
        f" {plural(len(snap.derivatives), 'derivative')}"
    )
    if snap.onchain is not None and snap.onchain.tvl is not None:
        lines.append(
            f"tvl          {fmt_compact(snap.onchain.tvl)}"
            f"   ({snap.onchain.defillama_slug})"
        )
    errors = len(dq.errors)
    detail = "no errors" if errors == 0 else plural(errors, "error")
    lines.append(f"quality      {dq.status} ({detail})")
    return "\n".join(indent + line for line in lines)


def venues_table(snap: TickerSnapshot, *, indent: str = "") -> str:
    """Per-venue bid/ask/mid with spread, deviation and provenance flags."""
    headers = ["venue", "symbol", "bid", "ask", "mid", "spread", "dev%", "age", "flags"]
    rows = [
        [
            v.exchange,
            v.symbol,
            fmt_price(v.bid),
            fmt_price(v.ask),
            fmt_price(v.mid),
            fmt_bps(v.spread_bps),
            fmt_pct(v.deviation_pct, signed=True),
            fmt_age(v.timestamp),
            _flag(stale=v.is_stale, outlier=v.is_outlier, excluded=v.is_excluded),
        ]
        for v in snap.venues
    ]
    return table(headers, rows, indent=indent)


def orderbook_table(snap: TickerSnapshot, *, indent: str = "") -> str:
    """Top-of-book and depth per venue."""
    headers = ["venue", "best bid", "best ask", "mid", "spread", "bid depth", "ask depth", "imb"]
    rows = [
        [
            b.exchange,
            fmt_price(b.best_bid),
            fmt_price(b.best_ask),
            fmt_price(b.mid),
            fmt_bps(b.spread_bps),
            fmt_number(b.bid_depth_base, digits=2),
            fmt_number(b.ask_depth_base, digits=2),
            fmt_pct(None if b.imbalance is None else b.imbalance * 100, signed=True),
        ]
        for b in snap.orderbooks
    ]
    return table(headers, rows, indent=indent)


def derivatives_table(snap: TickerSnapshot, *, indent: str = "") -> str:
    """Funding, open interest and mark/index per venue.

    Unsupported columns print ``-``; they are never inferred from other fields.
    """
    headers = [
        "venue", "symbol", "funding", "OI (quote)", "mark", "index", "age", "source"
    ]
    rows = [
        [
            d.exchange,
            d.symbol,
            fmt_pct(d.funding_rate_pct, digits=4),
            fmt_compact(d.open_interest_quote),
            fmt_price(d.mark_price),
            fmt_price(d.index_price),
            fmt_age(d.timestamp),
            d.provenance.source if d.provenance else NA,
        ]
        for d in snap.derivatives
    ]
    return table(headers, rows, indent=indent)


def onchain_block(snap: TickerSnapshot, *, indent: str = "", top: int = 5) -> str:
    """TVL plus the largest chain breakdown."""
    if snap.onchain is None:
        return f"{indent}onchain      (not applicable)"
    o = snap.onchain
    lines = [
        f"onchain      {fmt_compact(o.tvl)}"
        f"  ({o.defillama_slug}, {o.category or 'uncategorised'})"
    ]
    for chain in o.chains[:top]:
        lines.append(f"             {chain.chain:<20} {fmt_compact(chain.tvl)}")
    if len(o.chains) > top:
        lines.append(f"             ... and {len(o.chains) - top} more chains")
    return "\n".join(indent + line for line in lines)


# --------------------------------------------------------------------------- composites

#: Section names accepted by :func:`render_report` and :func:`render_markdown`.
_SNAPSHOT_SECTIONS = (
    "summary",
    "venues",
    "orderbook",
    "derivatives",
    "onchain",
    "quality",
    "provenance",
)


def _validate_sections(
    sections: tuple[str, ...], *, history: bool = False
) -> None:
    """Raise ``ValueError`` if ``sections`` names a block the report cannot render."""
    validate_sections(sections, _HISTORY_SECTIONS if history else _SNAPSHOT_SECTIONS)


def render_report(
    snap: TickerSnapshot,
    *,
    sections: tuple[str, ...] = _SNAPSHOT_SECTIONS,
    indent: str = "",
    provenance_top: int | None = None,
) -> str:
    """A complete human-readable report.

    ``sections`` selects which blocks appear, in the given order; an empty tuple renders
    only the summary.
    """
    _validate_sections(sections)

    def provenance_block() -> str:
        block = provenance_table(snap, indent=indent)
        if provenance_top is not None:
            lines = block.splitlines()
            block = "\n".join(lines[: provenance_top + 2])
        return block

    builders: dict[str, Any] = {
        "summary": lambda: summary_block(snap, indent=indent),
        "venues": lambda: venues_table(snap, indent=indent),
        "orderbook": lambda: orderbook_table(snap, indent=indent),
        "derivatives": lambda: derivatives_table(snap, indent=indent),
        "onchain": lambda: onchain_block(snap, indent=indent),
        "quality": lambda: quality_block(snap, indent=indent),
        "provenance": provenance_block,
    }
    titles = {
        "summary": "SUMMARY",
        "venues": "VENUES",
        "orderbook": "ORDER BOOKS",
        "derivatives": "DERIVATIVES",
        "onchain": "ONCHAIN",
        "quality": "DATA QUALITY",
        "provenance": "PROVENANCE",
    }
    return render_section_blocks(sections, titles, builders, indent=indent)


def render_markdown(snap: TickerSnapshot, *, sections: tuple[str, ...] | None = None) -> str:
    """The report as a fenced markdown document, suitable for a PR or an issue."""
    wanted = sections or ("summary", "venues", "derivatives", "quality")
    body = render_report(snap, sections=wanted)
    title = f"# {snap.identity.symbol} snapshot ({snap.generated_at.isoformat()})"
    return f"{title}\n\n```\n{body}\n```"


# --------------------------------------------------------------------------- pipelines


def rows_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render pipeline rows as CSV, one header and one line per row.

    Column order is the union of the row keys in first-seen order, so a batch of
    snapshots keeps ``flat_metrics``' stable shape. Missing values become an empty cell —
    never ``None``, ``null`` or ``0`` — matching the JSON form's ``null``. Datetimes are
    rendered as ISO-8601 through :func:`~tickerkit.models.jsonify`.
    """
    if not rows:
        return ""
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: "" if (value := jsonify(row.get(key))) is None else value
                for key in columns
            }
        )
    return buffer.getvalue()


def to_records(snap: TickerSnapshot) -> dict[str, list[dict[str, Any]]]:
    """Normalised row lists for the tabular sections — no pandas required.

    Keys mirror :meth:`TickerSnapshot.to_dataframes`, but these are plain dicts so a
    pipeline can consume them without importing pandas. Every row that has a provenance
    object carries its ``source``/``fetched_at``; ``trades`` do not, because
    :class:`~tickerkit.models.Trade` has no provenance of its own.
    """
    records: dict[str, list[dict[str, Any]]] = {}

    records["venues"] = [
        {
            "exchange": v.exchange,
            "symbol": v.symbol,
            "quote_currency": v.quote_currency,
            "bid": v.bid,
            "ask": v.ask,
            "last": v.last,
            "mid": v.mid,
            "spread": v.spread,
            "spread_bps": v.spread_bps,
            "volume_24h_base": v.volume_24h_base,
            "volume_24h_quote": v.volume_24h_quote,
            "timestamp": v.timestamp,
            "timestamp_missing": v.timestamp_missing,
            "is_stale": v.is_stale,
            "is_outlier": v.is_outlier,
            "is_excluded": v.is_excluded,
            "deviation_pct": v.deviation_pct,
            "deviation_bps": v.deviation_bps,
            "source": v.provenance.source if v.provenance else None,
            "fetched_at": v.provenance.fetched_at if v.provenance else None,
        }
        for v in snap.venues
    ]

    records["orderbooks"] = [
        {
            "exchange": b.exchange,
            "symbol": b.symbol,
            "best_bid": b.best_bid,
            "best_ask": b.best_ask,
            "mid": b.mid,
            "spread_bps": b.spread_bps,
            "bid_depth_base": b.bid_depth_base,
            "ask_depth_base": b.ask_depth_base,
            "imbalance": b.imbalance,
            "levels_bid": len(b.bids),
            "levels_ask": len(b.asks),
            "timestamp": b.timestamp,
            "source": b.provenance.source if b.provenance else None,
            "fetched_at": b.provenance.fetched_at if b.provenance else None,
        }
        for b in snap.orderbooks
    ]

    records["trades"] = [
        {
            "exchange": t.exchange,
            "symbol": t.symbol,
            "timestamp": t.timestamp,
            "price": t.price,
            "amount": t.amount,
            "side": t.side,
            "trade_id": t.trade_id,
        }
        for t in snap.trades
    ]

    ohlcv: list[dict[str, Any]] = []
    for series in snap.ohlcv:
        for candle in series.candles:
            ohlcv.append({
                "exchange": series.exchange,
                "symbol": series.symbol,
                "timeframe": series.timeframe,
                "timestamp": candle.timestamp,
                "open": candle.open,
                "high": candle.high,
                "low": candle.low,
                "close": candle.close,
                "volume": candle.volume,
                "source": series.provenance.source if series.provenance else None,
                "fetched_at": series.provenance.fetched_at if series.provenance else None,
            })
    records["ohlcv"] = ohlcv

    records["derivatives"] = [
        {
            "exchange": d.exchange,
            "symbol": d.symbol,
            "contract_type": d.contract_type,
            "funding_rate": d.funding_rate,
            "funding_rate_pct": d.funding_rate_pct,
            "open_interest_quote": d.open_interest_quote,
            "mark_price": d.mark_price,
            "index_price": d.index_price,
            "basis": d.basis,
            "timestamp": d.timestamp,
            "source": d.provenance.source if d.provenance else None,
            "fetched_at": d.provenance.fetched_at if d.provenance else None,
        }
        for d in snap.derivatives
    ]
    return records


def flat_metrics(snap: TickerSnapshot) -> dict[str, Any]:
    """One flat row per asset, for appending to a DataFrame or a CSV.

    Keys are stable and snake_case. Absent measurements are ``None`` (JSON ``null``),
    never ``0``. Error counts are included so a downstream job can filter on degraded
    snapshots without re-reading the snapshot.
    """
    m = snap.market
    dq = snap.data_quality
    prices = [v.mid for v in snap.venues if v.mid is not None]
    spreads = [v.spread_bps for v in snap.venues if v.spread_bps is not None]
    funding = [d.funding_rate for d in snap.derivatives if d.funding_rate is not None]
    oi = [d.open_interest_quote for d in snap.derivatives if d.open_interest_quote is not None]
    # `market:price` is the provenance of the number actually in `price` (consensus or
    # aggregator); `market:aggregated_price` is always the aggregator's, for comparison.
    agg_prov = m.provenance.get("market:aggregated_price") or m.provenance.get("aggregated")
    price_prov = m.provenance.get("market:price") or agg_prov

    return {
        "symbol": snap.identity.symbol,
        "name": snap.identity.name,
        "coingecko_id": snap.identity.coingecko_id,
        "quote_currency": m.quote_currency,
        "price": m.price,
        "consensus_price": m.consensus_price,
        "aggregated_price": m.aggregated_price,
        "consensus_inputs": m.consensus_inputs,
        "consensus_method": m.consensus_method,
        "consensus_spread_pct": m.consensus_spread_pct,
        "consensus_low_confidence": m.consensus_low_confidence,
        "change_24h_pct": m.change_24h_pct,
        "volume_24h": m.volume_24h,
        "market_cap": m.market_cap,
        "fdv": m.fdv,
        "circulating_supply": m.circulating_supply,
        "max_supply": m.max_supply,
        "ath": m.ath,
        "atl": m.atl,
        "venue_count": len(snap.venues),
        "min_venue_price": min(prices) if prices else None,
        "max_venue_price": max(prices) if prices else None,
        "median_spread_bps": (sorted(spreads)[len(spreads) // 2] if spreads else None),
        "outlier_count": len(dq.excluded_outliers),
        "stale_count": len(dq.stale_flags),
        "derivative_count": len(snap.derivatives),
        "mean_funding_rate": (sum(funding) / len(funding) if funding else None),
        "total_open_interest_quote": (sum(oi) if oi else None),
        "tvl": snap.onchain.tvl if snap.onchain else None,
        "defillama_slug": snap.onchain.defillama_slug if snap.onchain else None,
        "error_count": len(dq.errors),
        "missing_count": len(dq.missing),
        "ambiguity_count": len(dq.ambiguities),
        "providers_used": ",".join(dq.providers_used),
        "status": dq.status,
        "usable": dq.usable,
        "degraded": dq.degraded,
        "price_source": price_prov.source if price_prov else None,
        "price_fetched_at": price_prov.fetched_at if price_prov else None,
        "aggregated_price_source": agg_prov.source if agg_prov else None,
        "generated_at": snap.generated_at,
    }


def snapshot_to_frame_row(snap: TickerSnapshot) -> dict[str, Any]:
    """Alias for :func:`flat_metrics`, named for the DataFrame use case."""
    return flat_metrics(snap)


__all__ = [
    "NA",
    "QualityCarrier",
    "coverage_text",
    "derivatives_table",
    "flat_metrics",
    "fmt_age",
    "fmt_bps",
    "fmt_compact",
    "fmt_number",
    "fmt_pct",
    "fmt_price",
    "fmt_time",
    "history_consensus_table",
    "history_flat_metrics",
    "history_sources_table",
    "history_summary_block",
    "history_to_records",
    "onchain_block",
    "orderbook_table",
    "plural",
    "provenance_table",
    "quality_block",
    "render_history_markdown",
    "render_history_report",
    "render_markdown",
    "render_report",
    "rows_to_csv",
    "snapshot_to_frame_row",
    "summary_block",
    "table",
    "to_records",
    "venues_table",
]