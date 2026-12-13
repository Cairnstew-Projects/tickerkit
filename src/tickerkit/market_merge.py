"""Merging aggregator market snapshots and reporting their disagreements.

The orchestrator receives one :class:`~tickerkit.models.Market` per aggregator. This
module owns the policy for combining them: field-by-field precedence, provenance for the
winning value, coherence checks for derived field groups, and cross-aggregator price
disagreements. Keeping it separate leaves :mod:`tickerkit.core` focused on orchestration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from .models import Discrepancy, Market, Provenance, finite

#: Market fields merged across aggregators, in precedence order. Consensus fields are
#: handled separately because they are recomputed by :mod:`tickerkit.reconcile`.
_MARKET_MERGE_FIELDS: tuple[str, ...] = (
    "aggregated_price",
    "change_24h",
    "change_24h_pct",
    "high_24h",
    "low_24h",
    "volume_24h",
    "market_cap",
    "fdv",
    "circulating_supply",
    "total_supply",
    "max_supply",
    "ath",
    "ath_date",
    "ath_change_pct",
    "atl",
    "atl_date",
    "atl_change_pct",
)

#: Field groups that are derived from one source and lose meaning when mixed. Merging
#: is still field-by-field (so a hole can be filled), but if a group ends up spanning
#: providers the snapshot records a discrepancy rather than pretending the numbers are
#: mutually consistent.
_MARKET_COHERENCE_BLOCKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("24h change", ("change_24h", "change_24h_pct")),
    ("all-time high", ("ath", "ath_date", "ath_change_pct")),
    ("all-time low", ("atl", "atl_date", "atl_change_pct")),
)


def _market_coherence_discrepancies(
    provenance: dict[str, Provenance],
) -> tuple[Discrepancy, ...]:
    """Report derived market fields that were merged from different providers."""
    out: list[Discrepancy] = []
    for label, fields in _MARKET_COHERENCE_BLOCKS:
        sources = {
            field: provenance[f"market:{field}"].source
            for field in fields
            if f"market:{field}" in provenance
        }
        distinct = sorted(set(sources.values()))
        if len(distinct) < 2:
            continue
        detail = "; ".join(f"{field}={source}" for field, source in sources.items())
        out.append(
            Discrepancy(
                kind="market_field_source_mismatch",
                detail=(
                    f"{label} fields come from different sources, so they may not be "
                    f"mutually consistent: {detail}"
                ),
                left_source=", ".join(distinct),
            )
        )
    return tuple(out)


def _market_source(market: Market) -> Provenance | None:
    """A representative provenance for a provider's :class:`Market`."""
    for provenance in market.provenance.values():
        return provenance
    return None


def _merge_markets(
    markets: Sequence[Market],
    quote: str,
    base_provenance: dict[str, Provenance],
) -> tuple[Market, dict[str, Provenance]]:
    """Merge aggregator markets field by field, first non-``None`` value wins.

    A lower-priority provider is only consulted for fields the higher-priority provider
    left ``None``. Unlike the previous ``markets[0]`` behaviour, a field fetched by a
    second source is never silently discarded. ``provenance`` records the winning source
    per field (``market:<field>``) alongside the source-group keys.
    """
    provenance: dict[str, Provenance] = dict(base_provenance)
    values: dict[str, Any] = {}
    contributing: set[int] = set()

    for index, market in enumerate(markets):
        source = _market_source(market)
        contributed = False
        for name in _MARKET_MERGE_FIELDS:
            if name in values:
                continue
            value = getattr(market, name)
            if value is None:
                continue
            if name == "aggregated_price":
                # A non-positive or non-finite price is not a price. Dropping it here
                # keeps Market.price from presenting 0/NaN as usable data and lets a
                # lower-priority aggregator (or the missing-field explanation) take over.
                price = finite(value)
                if price is None or price <= 0:
                    continue
                value = price
            values[name] = value
            contributed = True
            if source is not None:
                provenance[f"market:{name}"] = source
        if contributed:
            contributing.add(index)

    # A provider may already fill the consensus fields (tests and future providers do);
    # reconciliation overwrites them later, so first non-None is fine here.
    for name in ("consensus_price", "consensus_method"):
        if name in values:
            continue
        for market in markets:
            value = getattr(market, name)
            if value is not None:
                values[name] = value
                break
    values.setdefault("consensus_inputs", markets[0].consensus_inputs if markets else 0)

    for index in sorted(contributing):
        provenance.update(markets[index].provenance)

    values["provenance"] = provenance
    return replace(Market(quote_currency=quote), **values), provenance


def _aggregator_disagreements(
    markets: Sequence[Market], threshold_pct: float
) -> tuple[Discrepancy, ...]:
    """Record aggregator prices that disagree with the highest-priority aggregator.

    Price disagreement between CoinGecko/CoinPaprika/CMC is a data-quality fact that
    used to be thrown away with the discarded ``Market`` objects.
    """
    priced: list[tuple[str, float]] = []
    for market in markets:
        price = market.aggregated_price
        if price is None or price <= 0:
            continue
        source = _market_source(market)
        priced.append((source.source if source else "aggregator", price))
    if len(priced) < 2:
        return ()

    primary_source, primary_price = priced[0]
    discrepancies: list[Discrepancy] = []
    for source, price in priced[1:]:
        deviation = (price - primary_price) / primary_price * 100.0
        if abs(deviation) <= threshold_pct:
            continue
        discrepancies.append(
            Discrepancy(
                kind="aggregator_disagreement",
                detail=(
                    f"{source} price {price:.10g} deviates {deviation:+.3f}% from "
                    f"{primary_source} {primary_price:.10g}"
                ),
                left_source=source,
                left_value=price,
                right_source=primary_source,
                right_value=primary_price,
                deviation_pct=deviation,
            )
        )
    return tuple(discrepancies)


__all__ = [
    "_MARKET_COHERENCE_BLOCKS",
    "_MARKET_MERGE_FIELDS",
    "_aggregator_disagreements",
    "_market_coherence_discrepancies",
    "_merge_markets",
]
