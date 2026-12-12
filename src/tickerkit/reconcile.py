"""Reconciliation.

Turns many venue prices into one defensible consensus number, and records everything
needed to audit how that number was reached:

* **Consensus** — median across venues, with gross outliers removed first.
* **Outlier rejection** — a venue is excluded if it deviates from the median by more than
  ``outlier_pct``, or if its robust z-score (median absolute deviation) exceeds
  ``outlier_mad_z``. The z-score criterion only applies from ``min_venues_for_mad``
  venues up, because with three venues that agree to five significant figures the MAD is
  far too small to estimate dispersion and would reject ordinary venues. Every exclusion
  is recorded in ``DataQuality.excluded_outliers``.
* **Deviation flags** — any remaining venue deviating by more than the threshold is
  flagged on its :class:`~tickerkit.models.VenueTicker`.
* **Staleness** — data older than ``stale_seconds`` is flagged and, by default,
  excluded from the consensus; a stale price is not evidence about the current market.
* **Disagreement** — when venues are so far apart that no consensus can be defended, the
  median is returned as ``median_disputed`` with a recorded spread and a discrepancy,
  never a silent "clean" result. A consensus built on a single survivor is likewise
  marked low-confidence. A spread wider than ``consensus_spread_warn_pct`` across the
  survivors is recorded as ``consensus_wide_spread`` independently of trimming, because
  the per-venue outlier test can be silent while the median is still a rough answer.
* **Cross-source check** — the aggregator price is compared with the venue consensus and
  the divergence recorded at ``aggregator_check_pct`` (tighter than ``outlier_pct``).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from .capabilities import Capability
from .config import Config
from .models import (
    Discrepancy,
    MissingField,
    Provenance,
    TickerSnapshot,
    VenueTicker,
    as_utc,
    finite,
    jsonify,
)


@dataclass(frozen=True, slots=True)
class Consensus:
    """The outcome of combining venue prices."""

    price: float | None
    method: str
    inputs: int
    excluded: tuple[str, ...]
    deviations_pct: dict[str, float]
    stale_excluded: tuple[str, ...] = ()
    """Venues dropped because their data was older than ``stale_seconds``."""
    clock_skew_excluded: tuple[str, ...] = ()
    """Venues dropped because their timestamp was implausibly far in the future."""
    spread_pct: float | None = None
    """Full spread across priced venues, as a percent of the consensus centre."""
    low_confidence: bool = False
    """True when the venue set was too divergent or too thin to defend the median."""
    wide_spread_pct: float | None = None
    """Spread across the venues that *survived* trimming, when it exceeds
    ``consensus_spread_warn_pct``.

    Non-``None`` means the warning fired. This is separate from :attr:`spread_pct`,
    which includes trimmed outliers: a rogue venue that was correctly excluded must not
    re-surface as a "wide spread" warning about the survivors.
    """

    @property
    def method_detail(self) -> str:
        parts = [f"n={self.inputs}", f"excluded={len(self.excluded)}"]
        if self.stale_excluded:
            parts.append(f"stale={len(self.stale_excluded)}")
        if self.clock_skew_excluded:
            parts.append(f"skew={len(self.clock_skew_excluded)}")
        return f"{self.method}({', '.join(parts)})"


def _venue_price(ticker: VenueTicker) -> float | None:
    """Best available price for a venue: a valid mid, else last, else one valid side.

    A crossed or non-positive quote has no trustworthy midpoint, so it is not used. If
    both sides are present but unusable, only ``last`` may speak for the venue; a single
    one-sided quote is still usable when the other side is genuinely absent.
    """
    mid = ticker.mid
    if mid is not None:
        return mid
    last = finite(ticker.last)
    if last is not None and last > 0:
        return last
    if ticker.bid is not None and ticker.ask is not None:
        # Both sides exist, so the quote is crossed/non-positive rather than incomplete.
        return None
    value = finite(ticker.bid if ticker.ask is None else ticker.ask)
    return value if value is not None and value > 0 else None


def median_absolute_deviation(values: list[float], centre: float) -> float:
    """Unscaled median absolute deviation: ``median(|x - centre|)``.

    Left unscaled to match the definition. :func:`robust_z_scores` applies the 1.4826
    consistency constant itself when it needs a scale estimate.
    """
    if not values:
        return 0.0
    return statistics.median(abs(v - centre) for v in values)


def robust_z_scores(values: list[float], centre: float) -> list[float]:
    """Modified z-scores: ``0.6745 * (x - median) / MAD``.

    Falls back to a plain deviation when MAD is zero, which happens when venues agree
    exactly — in that case nothing is an outlier, which is the desired behaviour.
    """
    if not values:
        return []
    mad = median_absolute_deviation(values, centre)
    if mad <= 0:
        return [0.0 for _ in values]
    return [0.6745 * (v - centre) / mad for v in values]


def _is_gross_outlier(value: float, centre: float, threshold: Decimal) -> bool:
    if centre <= 0:
        return False
    deviation = abs(value - centre) / centre
    return deviation > float(threshold)


def build_consensus(
    tickers: tuple[VenueTicker, ...],
    config: Config,
    now: datetime | None = None,
) -> Consensus:
    """Compute the consensus price across venues.

    A venue is excluded when *either* criterion fires:

    1. **Gross deviation** — it sits more than ``outlier_pct`` away from the median.
    2. **Robust z-score** — its median-absolute-deviation z-score exceeds
       ``outlier_mad_z``. This only applies when MAD is non-zero.

    The two are unioned rather than intersected on purpose. A robust z-score alone has
    almost no power against a *single* outlier among few venues: with prices
    ``[100, 100, 5000]`` the MAD is zero, so every z-score collapses to 0 and the rogue
    venue survives — precisely the case this function exists to catch. Requiring both
    would therefore silently disable outlier rejection in the most common scenario.

    When ``now`` is supplied and ``config.exclude_stale_from_consensus`` is set, venues
    older than ``stale_seconds`` are dropped before the median. If *every* priced venue
    looks anomalous, the median is still returned but labelled ``median_disputed`` and
    marked low-confidence: previously the exclusions were silently discarded, which
    turned the worst disagreement into the cleanest-looking result.
    """
    stale_excluded: list[str] = []
    clock_skew_excluded: list[str] = []
    cutoff = now - timedelta(seconds=config.stale_seconds) if now is not None else None
    skew_cutoff = (
        now + timedelta(seconds=config.max_clock_skew_seconds)
        if now is not None
        else None
    )

    priced: list[tuple[str, float]] = []
    for ticker in tickers:
        if (
            cutoff is not None
            and config.exclude_stale_from_consensus
            and ticker.timestamp is not None
            and ticker.timestamp < cutoff
        ):
            stale_excluded.append(ticker.exchange)
            continue
        if (
            skew_cutoff is not None
            and ticker.timestamp is not None
            and ticker.timestamp > skew_cutoff
        ):
            # A timestamp beyond our own clock by more than the skew allowance cannot be
            # treated as fresh: its age is negative, so it would beat every live venue.
            clock_skew_excluded.append(ticker.exchange)
            continue
        price = _venue_price(ticker)
        if price is not None and price > 0:
            priced.append((ticker.exchange, price))

    if not priced:
        return Consensus(
            price=None,
            method="median",
            inputs=0,
            excluded=(),
            deviations_pct={},
            stale_excluded=tuple(stale_excluded),
            clock_skew_excluded=tuple(clock_skew_excluded),
        )

    threshold = config.outlier_threshold()
    values = [p for _, p in priced]
    centre = statistics.median(values)

    # The MAD criterion needs enough venues to estimate dispersion at all. With three
    # venues 0.003% apart the MAD is ~1e-5 of the price, so a single point sitting a
    # hair above the median scores z > 3.5 and gets excluded even though it agrees to
    # five significant figures. Below the floor the gross percentage test carries the
    # decision on its own.
    use_statistical = len(priced) >= config.min_venues_for_mad
    z_scores = robust_z_scores(values, centre) if use_statistical else []
    mad_nonzero = use_statistical and median_absolute_deviation(values, centre) > 0

    keep: list[tuple[str, float]] = []
    excluded: list[str] = []
    for index, (exchange, price) in enumerate(priced):
        gross = _is_gross_outlier(price, centre, threshold)
        z = z_scores[index] if z_scores else 0.0
        statistical = mad_nonzero and abs(z) > config.outlier_mad_z
        if gross or statistical:
            excluded.append(exchange)
        else:
            keep.append((exchange, price))

    disputed = False
    method = "median"
    if not keep:
        # Every venue looked anomalous. There is no defensible subset to trim to, so the
        # median stands — but the result must not masquerade as a clean consensus.
        disputed = True
        keep = list(priced)
        excluded = []
        method = "median_disputed"
    elif excluded:
        method = "median_outlier_trimmed"
        # Recompute the centre from survivors so the consensus is not dragged by them.
        centre = statistics.median([p for _, p in keep])

    deviations = {
        exchange: (price - centre) / centre * 100.0 if centre > 0 else 0.0
        for exchange, price in priced
    }
    spread = None
    if centre > 0:
        spread = (max(values) - min(values)) / centre * 100.0
    # A single surviving venue cannot be cross-checked, so the median is never a
    # defensible consensus even when no two venues disagreed. This includes the case
    # where stale exclusions left exactly one priced venue: ``priced`` is built after
    # staleness filtering, so testing only ``priced`` would silently clear the flag.
    low_confidence = disputed or len(keep) < 2

    # A spread wide enough that the median is not a meaningful single number is a
    # data-quality fact even when nothing crossed the per-venue outlier threshold. Two
    # venues 4.7% apart are each within a 5% outlier bound, so the gross test stays
    # silent and the result used to read "ok". The check runs on the *surviving* venues
    # only: a rogue venue that trimming already removed must not raise this alarm.
    wide_spread_pct: float | None = None
    keep_values = [p for _, p in keep]
    if not low_confidence and len(keep_values) >= 2 and centre > 0:
        survivor_spread = (max(keep_values) - min(keep_values)) / centre * 100.0
        if survivor_spread > config.consensus_spread_warn_pct:
            wide_spread_pct = survivor_spread

    return Consensus(
        price=centre,
        method=method,
        inputs=len(keep),
        excluded=tuple(excluded),
        deviations_pct=deviations,
        stale_excluded=tuple(stale_excluded),
        clock_skew_excluded=tuple(clock_skew_excluded),
        spread_pct=spread,
        low_confidence=low_confidence,
        wide_spread_pct=wide_spread_pct,
    )


def mark_venues(
    tickers: tuple[VenueTicker, ...], consensus: Consensus, config: Config, now: datetime
) -> tuple[VenueTicker, ...]:
    """Attach outlier/deviation/staleness/clock-skew/quote flags to each venue ticker."""
    threshold_pct = config.outlier_pct
    cutoff = now - timedelta(seconds=config.stale_seconds)
    skew_cutoff = now + timedelta(seconds=config.max_clock_skew_seconds)
    flagged: list[VenueTicker] = []
    for ticker in tickers:
        deviation = consensus.deviations_pct.get(ticker.exchange)
        is_excluded = (
            ticker.exchange in consensus.excluded
            or ticker.exchange in consensus.stale_excluded
            or ticker.exchange in consensus.clock_skew_excluded
        )
        is_deviant = deviation is not None and abs(deviation) > threshold_pct
        stale = ticker.timestamp is not None and ticker.timestamp < cutoff
        skewed = ticker.timestamp is not None and ticker.timestamp > skew_cutoff
        quote_invalid = (
            ticker.bid is not None
            and ticker.ask is not None
            and (ticker.bid <= 0 or ticker.ask <= 0 or ticker.ask < ticker.bid)
        )
        flagged.append(
            replace(
                ticker,
                is_outlier=(ticker.exchange in consensus.excluded) or is_deviant,
                is_excluded=is_excluded,
                timestamp_missing=ticker.timestamp is None,
                deviation_pct=deviation,
                deviation_bps=(deviation * 100.0) if deviation is not None else None,
                is_stale=stale,
                clock_skew=skewed,
                quote_invalid=quote_invalid,
            )
        )
    return tuple(flagged)


def cross_check(
    consensus: Consensus,
    aggregated_price: float | None,
    aggregated_source: str,
    threshold_pct: float,
) -> tuple[Discrepancy, ...]:
    """Compare the aggregator price with the venue consensus."""
    if consensus.price is None or not aggregated_price or aggregated_price <= 0:
        return ()
    deviation = (aggregated_price - consensus.price) / consensus.price * 100.0
    if abs(deviation) <= threshold_pct:
        return ()
    return (
        Discrepancy(
            kind="aggregator_vs_consensus",
            detail=(
                f"{aggregated_source} price deviates {deviation:+.3f}% from the "
                f"median of {consensus.inputs} venue(s)"
            ),
            left_source=aggregated_source,
            left_value=aggregated_price,
            right_source=f"consensus({consensus.method})",
            right_value=consensus.price,
            deviation_pct=deviation,
        ),
    )


def stale_flags(tickers: tuple[VenueTicker, ...], config: Config, now: datetime) -> tuple[str, ...]:
    """Names of venues whose data is older than the configured staleness threshold."""
    cutoff = now - timedelta(seconds=config.stale_seconds)
    return tuple(
        f"{t.exchange} (age={_age_text(t.timestamp, now)})"
        for t in tickers
        if t.timestamp is not None and t.timestamp < cutoff
    )


def _age_text(timestamp: datetime | None, now: datetime) -> str:
    if timestamp is None:
        return "unknown"
    seconds = (now - timestamp).total_seconds()
    if seconds < 0:
        # A future timestamp has no meaningful "age"; say so rather than print a
        # negative number that reads as fresh.
        return f"{-seconds:.0f}s in the future"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def apply_consensus(
    snapshot: TickerSnapshot, config: Config, now: datetime
) -> TickerSnapshot:
    """Fold reconciliation results back into the snapshot.

    Returns a new snapshot with consensus price/method filled in, venue flags applied,
    discrepancies recorded, and the excluded-outlier / stale-flag lists populated. Any
    discrepancies already recorded during assembly (e.g. aggregator disagreement) are
    preserved rather than overwritten.
    """
    consensus = build_consensus(snapshot.venues, config, now)
    venues = mark_venues(snapshot.venues, consensus, config, now)
    venue_prices = {ticker.exchange: _venue_price(ticker) for ticker in snapshot.venues}

    aggregated_prov = _aggregated_provenance(snapshot)
    aggregated_source = aggregated_prov.source if aggregated_prov else "aggregator"
    aggregated_at = as_utc(aggregated_prov.exchange_timestamp) if (
        aggregated_prov is not None and aggregated_prov.exchange_timestamp is not None
    ) else None
    # Normalise the aggregator price once: 0/negative/NaN is not a price, and treating
    # it as one would let a priceless snapshot read as usable.
    aggregated_price = finite(snapshot.market.aggregated_price)
    if aggregated_price is not None and aggregated_price <= 0:
        aggregated_price = None
    aggregator_stale = (
        aggregated_price is not None
        and aggregated_at is not None
        and (as_utc(now) - aggregated_at).total_seconds() > config.aggregator_stale_seconds
    )

    discrepancies = list(snapshot.data_quality.discrepancies)
    if aggregator_stale and aggregated_at is not None:
        # Do not also run the cross-check: a stale aggregator disagreeing with the
        # consensus is expected, and presenting it as a disagreement would blame the
        # venues for the aggregator's age.
        discrepancies.append(
            Discrepancy(
                kind="aggregator_stale",
                detail=(
                    f"{aggregated_source} data was older than "
                    f"{config.aggregator_stale_seconds:g}s "
                    f"(age={_age_text(aggregated_at, as_utc(now))})"
                ),
                left_source=aggregated_source,
                left_value=aggregated_price,
            )
        )
    else:
        discrepancies.extend(
            cross_check(
                consensus,
                aggregated_price,
                aggregated_source,
                config.aggregator_check_pct,
            )
        )
    for exchange in consensus.excluded:
        deviation = consensus.deviations_pct.get(exchange)
        if deviation is None:
            reason = "was excluded from the consensus as an outlier"
        elif abs(deviation) > config.outlier_pct:
            reason = (
                f"deviated more than {config.outlier_pct:g}% from the median "
                f"(deviation {deviation:+.3f}%) and was excluded from the consensus"
            )
        else:
            # The gross bound did not fire; the MAD z-score test is what excluded it.
            reason = (
                f"was a robust statistical outlier (deviation {deviation:+.3f}% from "
                f"the median, inside the {config.outlier_pct:g}% gross bound) and was "
                "excluded from the consensus"
            )
        discrepancies.append(
            Discrepancy(
                kind="outlier_excluded",
                detail=f"{exchange} {reason}",
                left_source=exchange,
                left_value=venue_prices.get(exchange),
                right_source="consensus(median)",
                right_value=consensus.price,
                deviation_pct=deviation,
            )
        )
    for exchange in consensus.stale_excluded:
        age = next(
            (v.timestamp for v in venues if v.exchange == exchange),
            None,
        )
        discrepancies.append(
            Discrepancy(
                kind="stale_excluded",
                detail=(
                    f"{exchange} data was older than {config.stale_seconds:g}s "
                    f"(age={_age_text(age, now)}) and was excluded from the consensus"
                ),
                left_source=exchange,
            )
        )
    for exchange in consensus.clock_skew_excluded:
        age = next(
            (v.timestamp for v in venues if v.exchange == exchange),
            None,
        )
        discrepancies.append(
            Discrepancy(
                kind="clock_skew",
                detail=(
                    f"{exchange} published a timestamp more than "
                    f"{config.max_clock_skew_seconds:g}s in the future "
                    f"(skew={_age_text(age, now)}); it was excluded from the consensus"
                ),
                left_source=exchange,
            )
        )
    for venue in venues:
        if venue.quote_invalid:
            discrepancies.append(
                Discrepancy(
                    kind="crossed_quote",
                    detail=(
                        f"{venue.exchange} bid/ask are unusable "
                        f"(bid={venue.bid}, ask={venue.ask}); mid and spread were omitted"
                    ),
                    left_source=venue.exchange,
                    left_value=venue.bid,
                    right_value=venue.ask,
                )
            )
    if consensus.low_confidence and consensus.price is not None:
        spread = consensus.spread_pct
        detail = (
            f"venue consensus is low-confidence ({consensus.method_detail})"
            if spread is None
            else f"venue prices span {spread:.2f}% around the median; "
            f"consensus is low-confidence ({consensus.method_detail})"
        )
        discrepancies.append(
            Discrepancy(
                kind="consensus_disagreement",
                detail=detail,
                left_source="venue_set",
                right_source="consensus(median)",
                right_value=consensus.price,
                deviation_pct=spread,
            )
        )
    elif consensus.wide_spread_pct is not None and consensus.price is not None:
        # Not low-confidence (enough venues survived), but too spread out to call clean.
        discrepancies.append(
            Discrepancy(
                kind="consensus_wide_spread",
                detail=(
                    f"venue prices span {consensus.wide_spread_pct:.2f}% around the "
                    f"median, above the {config.consensus_spread_warn_pct:g}% warning "
                    f"threshold ({consensus.method_detail})"
                ),
                left_source="venue_set",
                right_source="consensus(median)",
                right_value=consensus.price,
                deviation_pct=consensus.wide_spread_pct,
            )
        )

    quality = replace(
        snapshot.data_quality,
        discrepancies=tuple(discrepancies),
        excluded_outliers=consensus.excluded,
        stale_flags=stale_flags(venues, config, now),
    )

    # Record the provenance of the number that ``market.price`` will actually return.
    # Without this, a consumer looking for "where did this price come from" finds only
    # the aggregator's entry even when the venue consensus won.
    provenance = dict(snapshot.market.provenance)
    if consensus.price is not None:
        provenance["market:price"] = Provenance(
            source=f"consensus({consensus.method_detail})",
            capability=Capability.VENUE_TICKER,
            fetched_at=now,
            notes=(
                f"median of {consensus.inputs} venue(s); per-venue provenance is on "
                "each venues[] entry",
            ),
        )
    elif aggregated_price is not None and aggregated_prov is not None:
        # No venue consensus: ``Market.price`` falls back to the aggregator price.
        provenance["market:price"] = aggregated_prov

    market = replace(
        snapshot.market,
        consensus_price=consensus.price,
        consensus_method=consensus.method_detail if consensus.price is not None else None,
        consensus_inputs=consensus.inputs,
        consensus_spread_pct=consensus.spread_pct,
        consensus_low_confidence=consensus.low_confidence,
        aggregated_price=aggregated_price,
        provenance=provenance,
    )
    missing = snapshot.data_quality.missing
    if market.price is None and not any(m.field == "market.price" for m in missing):
        missing = (
            *missing,
            MissingField(
                field="market.price",
                reason="no provider returned a usable price",
            ),
        )
    stale = list(stale_flags(venues, config, now))
    if aggregator_stale and aggregated_at is not None:
        stale.append(
            f"aggregator:{aggregated_source} (age={_age_text(aggregated_at, as_utc(now))})"
        )
    # `data_quality.provenance` is the field-group map consumers read to answer "where
    # did this number come from". Add the price provenance there too, alongside the
    # per-field aggregator entries; recording it only on `market.provenance` left the
    # documented lookup for the returned price missing.
    quality_provenance = dict(snapshot.data_quality.provenance)
    price_provenance = provenance.get("market:price")
    if price_provenance is not None:
        quality_provenance["market:price"] = price_provenance
    quality = replace(
        snapshot.data_quality,
        provenance=quality_provenance,
        discrepancies=tuple(discrepancies),
        excluded_outliers=consensus.excluded,
        stale_flags=tuple(stale),
        missing=missing,
    )
    return replace(snapshot, venues=venues, market=market, data_quality=quality)


def _aggregated_provenance(snapshot: TickerSnapshot) -> Provenance | None:
    """The provenance of the price that actually won the aggregator merge.

    ``_merge_markets`` records per-field provenance under ``market:<field>``; the
    coarse ``aggregated`` key is CoinGecko-specific and may name a source that only
    supplied other fields. Prefer the per-field record, then fall back for snapshots
    built by older code.
    """
    provenance = snapshot.market.provenance
    return provenance.get("market:aggregated_price") or provenance.get("aggregated")


def summarise(snapshot: TickerSnapshot) -> dict[str, Any]:
    """A compact view of the reconciliation outcome, handy for the CLI and tests."""
    dq = snapshot.data_quality
    return {
        "price": snapshot.market.consensus_price,
        "method": snapshot.market.consensus_method,
        "inputs": snapshot.market.consensus_inputs,
        "spread_pct": snapshot.market.consensus_spread_pct,
        "low_confidence": snapshot.market.consensus_low_confidence,
        "wide_spread_pct": next(
            (d.deviation_pct for d in dq.discrepancies
             if d.kind == "consensus_wide_spread"),
            None,
        ),
        "excluded_outliers": list(dq.excluded_outliers),
        "stale": list(dq.stale_flags),
        "discrepancies": [jsonify(d) for d in dq.discrepancies],
        "errors": len(dq.errors),
    }


__all__ = [
    "Consensus",
    "apply_consensus",
    "build_consensus",
    "cross_check",
    "mark_venues",
    "median_absolute_deviation",
    "robust_z_scores",
    "stale_flags",
    "summarise",
]