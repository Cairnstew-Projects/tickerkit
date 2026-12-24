"""Formatting primitives and shared quality/provenance blocks for both reports."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol

from .models import DataQuality, utcnow

#: Rendered in place of a missing value.
NA = "-"


class QualityCarrier(Protocol):
    """Anything with a ``data_quality`` block: a snapshot or a history result.

    The two quality blocks render identically, so the shared formatters accept either
    rather than being duplicated per result type.
    """

    @property
    def data_quality(self) -> DataQuality: ...


# --------------------------------------------------------------------------- primitives


def fmt_price(value: float | None, quote: str | None = None, *, sig: int = 6) -> str:
    """A price with enough significant digits to stay useful across magnitudes.

    ``fmt_price(0.000003925)`` -> ``"3.925e-06"`` rather than ``"0.00000"``.
    """
    if value is None:
        return NA
    # "g" keeps small magnitudes readable (3.925e-06) while "," groups large ones
    # (81,795.5). The "#" flag is deliberately absent: it would preserve trailing zeros.
    body = f"{value:,.{sig}g}"
    return f"{body} {quote}" if quote else body


def fmt_number(value: float | None, *, digits: int = 2) -> str:
    """A fixed-point number with thousands separators."""
    return NA if value is None else f"{value:,.{digits}f}"


def fmt_compact(value: float | None, *, prefix: str = "") -> str:
    """A compact magnitude for market caps and volumes: ``1.64T``, ``43.61B``, ``-``."""
    if value is None:
        return NA
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    for cutoff, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if magnitude >= cutoff:
            return f"{sign}{prefix}{magnitude / cutoff:,.2f}{suffix}"
    return f"{sign}{prefix}{magnitude:,.2f}"


def fmt_pct(value: float | None, *, signed: bool = True, digits: int = 2) -> str:
    """A percentage, optionally signed. ``None`` -> ``-``."""
    if value is None:
        return NA
    return f"{value:+.{digits}f}%" if signed else f"{value:.{digits}f}%"


def fmt_bps(value: float | None, *, digits: int = 2) -> str:
    return NA if value is None else f"{value:.{digits}f}bps"


def fmt_age(timestamp: datetime | None, *, now: datetime | None = None) -> str:
    """How long ago a timestamp was: ``3s``, ``4m``, ``2.1h``, ``3d``."""
    if timestamp is None:
        return NA
    reference = now or utcnow()
    seconds = (reference - timestamp).total_seconds()
    if seconds < 0:
        return "in the future"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    if seconds < 172_800:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86_400:.1f}d"


def fmt_time(timestamp: datetime | None, *, short: bool = False) -> str:
    """An ISO-8601 UTC timestamp, or ``-``."""
    if timestamp is None:
        return NA
    text = timestamp.astimezone(UTC).isoformat()
    return text[11:19] if short else text


def plural(count: int, singular: str, suffix: str = "s") -> str:
    """``3 venues`` / ``1 venue``, for tidy counters."""
    return f"{count} {singular}{'' if count == 1 else suffix}"


def table(headers: list[str], rows: list[list[str]], *, indent: str = "") -> str:
    """An aligned plain-text table. Column widths follow the rendered cells."""
    if not rows:
        return f"{indent}(none)"
    widths: list[int] = []
    for i, header in enumerate(headers):
        column: list[list[str]] = [[str(header)]]
        for row in rows:
            column.append([str(row[i])])
        widest = 0
        for cell in column:
            widest = max(widest, len(cell[0]))
        widths.append(widest)
    lines: list[str] = []
    head: list[str] = []
    rule: list[str] = []
    for i, header in enumerate(headers):
        head.append(str(header).ljust(widths[i]))
        rule.append("-" * widths[i])
    lines.append(indent + "  ".join(head).rstrip())
    lines.append(indent + "  ".join(rule).rstrip())
    for row in rows:
        cells: list[str] = []
        for i, cell in enumerate(row):
            cells.append(str(cell).ljust(widths[i]))
        lines.append(indent + "  ".join(cells).rstrip())
    return "\n".join(lines)


# --------------------------------------------------------------------------- shared blocks


def provenance_table(snap: QualityCarrier, *, indent: str = "") -> str:
    """Every field group with its source and age — the audit trail."""
    now = utcnow()
    headers = ["group", "source", "fetched (UTC)", "exchange timestamp", "cached"]
    rows = [
        [
            key,
            prov.source,
            fmt_time(prov.fetched_at),
            fmt_time(prov.exchange_timestamp),
            "yes" if prov.cached else "no",
        ]
        for key, prov in sorted(snap.data_quality.provenance.items())
    ]
    body = table(headers, rows, indent=indent)
    if rows:
        newest = max(p.fetched_at for p in snap.data_quality.provenance.values())
        body += f"\n{indent}newest fetch is {fmt_age(newest, now=now)} old"
    return body


def quality_block(snap: QualityCarrier, *, indent: str = "") -> str:
    """Errors, discrepancies, ambiguities and missing-field explanations."""
    dq = snap.data_quality
    lines: list[str] = []
    for lim in dq.rate_limited:
        detail = [f"{lim.source}/{lim.capability}"]
        if lim.limit is not None:
            detail.append(f"quota {lim.limit}")
        if lim.retry_after is not None:
            detail.append(f"retry in {lim.retry_after:.0f}s")
        if lim.suppressed:
            detail.append("call suppressed, not sent")
        lines.append("rate limit   " + ": ".join(detail))
        if lim.remedy:
            lines.append(f"             remedy: {lim.remedy}")
    for err in dq.errors:
        # Throttles already have a dedicated, richer line above.
        if err.exception_type == "RateLimitExceeded":
            continue
        scope = "/".join(str(c) for c in (err.capabilities or (err.capability,)))
        kind = "" if err.kind == "error" else f"{err.kind} "
        lines.append(f"error        [{err.provider}/{scope}] "
                     f"{kind}{err.exception_type}: {err.message}")
    for skipped in dq.providers_skipped:
        lines.append(f"skipped      {skipped.provider}: {skipped.reason}")
    for disc in dq.discrepancies:
        lines.append(f"discrepancy  [{disc.kind}] {disc.detail}")
    for flag in dq.excluded_outliers:
        lines.append(f"outlier      {flag} excluded from the consensus")
    for flag in dq.stale_flags:
        lines.append(f"stale        {flag}")
    for amb in dq.ambiguities[:10]:
        lines.append(
            f"ambiguous    {amb.symbol} -> {amb.coingecko_id}"
            f" ({amb.name}) mcap {fmt_compact(amb.market_cap)}"
        )
    if len(dq.ambiguities) > 10:
        lines.append(f"ambiguous    ... and {len(dq.ambiguities) - 10} more")
    for item in dq.missing:
        lines.append(f"missing      {item.field}: {item.reason}")
    if not lines:
        lines.append("quality      clean: no errors, discrepancies or missing fields")
    return "\n".join(indent + line for line in lines)


# --------------------------------------------------------------------------- composites


def validate_sections(sections: tuple[str, ...], allowed: tuple[str, ...]) -> None:
    """Raise ``ValueError`` if a section name is not one the report can render."""
    for name in sections:
        if name not in allowed:
            raise ValueError(f"unknown section {name!r}; choose from {sorted(allowed)}")


def render_section_blocks(
    sections: tuple[str, ...],
    titles: dict[str, str],
    builders: dict[str, Any],
    *,
    indent: str = "",
) -> str:
    """Render selected report sections with a consistent title/footer layout."""
    parts: list[str] = []
    for name in sections:
        block = builders[name]()
        parts.append(f"{indent}--- {titles[name]} ---\n{block}")
    return "\n".join(parts)


__all__ = [
    "NA",
    "QualityCarrier",
    "fmt_age",
    "fmt_bps",
    "fmt_compact",
    "fmt_number",
    "fmt_pct",
    "fmt_price",
    "fmt_time",
    "plural",
    "provenance_table",
    "quality_block",
    "render_section_blocks",
    "table",
    "validate_sections",
]
