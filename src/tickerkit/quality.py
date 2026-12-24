"""Data-quality aggregation shared by the snapshot and history paths."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Protocol

from .capabilities import Capability
from .models import (
    Ambiguity,
    DataQuality,
    Discrepancy,
    MissingField,
    Provenance,
    ProviderError,
    RateLimitInfo,
    SkippedProvider,
)


class QualitySource(Protocol):
    """A provider context's quality fields, consumed while merging a result."""

    provenance: dict[str, Provenance]
    errors: list[ProviderError]
    rate_limited: list[RateLimitInfo]
    missing: list[MissingField]
    ambiguities: list[Ambiguity]
    discrepancies: list[Discrepancy]
    skipped: list[SkippedProvider]


def dedupe_throttled(items: list[RateLimitInfo]) -> tuple[RateLimitInfo, ...]:
    """Collapse duplicate throttle records for the same (source, capability) pair.

    A provider that fans out over several capabilities records the same exhausted
    source once per call. Listing "coingecko throttled, retry in 30s" eight times tells
    the reader nothing extra, so keep the first (the real 429, not a suppression).
    """
    out: list[RateLimitInfo] = []
    seen: set[tuple[str, Capability]] = set()
    for item in items:
        key = (item.source, item.capability)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return tuple(out)


def dedupe_skipped(items: list[SkippedProvider]) -> tuple[SkippedProvider, ...]:
    """Drop duplicate (provider, reason) skip records, preserving order."""
    seen: set[tuple[str, str]] = set()
    out: list[SkippedProvider] = []
    for item in items:
        key = (item.provider, item.reason)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return tuple(out)


def dedupe_errors(items: list[ProviderError]) -> tuple[ProviderError, ...]:
    """Collapse one incident recorded once per capability.

    A venue whose ticker, orderbook and trades endpoints all answer the same error is a
    single outage, but the orchestrator fans out per capability and used to record it
    three times. Merging on (provider, kind, exception type, message) keeps one record
    and folds every affected capability into ``capabilities``.
    """
    merged: dict[tuple[str, str, str, str], ProviderError] = {}
    order: list[tuple[str, str, str, str]] = []
    for item in items:
        key = (item.provider, item.kind, item.exception_type, item.message)
        if key not in merged:
            merged[key] = item
            order.append(key)
            continue
        previous = merged[key]
        capabilities = tuple(
            dict.fromkeys((*previous.capabilities, previous.capability, item.capability))
        )
        merged[key] = replace(previous, capabilities=capabilities)
    return tuple(merged[key] for key in order)


def merge_quality(
    resolution_quality: DataQuality,
    contexts: Mapping[str, QualitySource],
    contributed: set[str],
    *,
    skipped: Sequence[SkippedProvider] = (),
    base_provenance: Mapping[str, Provenance] | None = None,
    extra_discrepancies: Sequence[Discrepancy] = (),
) -> DataQuality:
    """Fold resolution and per-provider contexts into one de-duplicated quality block."""
    all_provenance = dict(
        base_provenance if base_provenance is not None else resolution_quality.provenance
    )
    all_errors: list[ProviderError] = list(resolution_quality.errors)
    all_missing: list[MissingField] = list(resolution_quality.missing)
    all_ambiguities: list[Ambiguity] = list(resolution_quality.ambiguities)
    all_throttled: list[RateLimitInfo] = list(resolution_quality.rate_limited)
    all_discrepancies: list[Discrepancy] = list(resolution_quality.discrepancies)
    all_skipped: list[SkippedProvider] = [
        *resolution_quality.providers_skipped,
        *skipped,
    ]
    used: list[str] = list(resolution_quality.providers_used)
    for name, context in contexts.items():
        all_provenance.update(context.provenance)
        all_errors.extend(context.errors)
        all_missing.extend(context.missing)
        all_ambiguities.extend(context.ambiguities)
        all_throttled.extend(context.rate_limited)
        all_discrepancies.extend(context.discrepancies)
        all_skipped.extend(context.skipped)
        if name in contributed and name not in used:
            used.append(name)
    return DataQuality(
        provenance=all_provenance,
        errors=dedupe_errors(all_errors),
        rate_limited=dedupe_throttled(all_throttled),
        ambiguities=tuple(all_ambiguities),
        discrepancies=(*all_discrepancies, *extra_discrepancies),
        missing=tuple(dict.fromkeys(all_missing)),
        providers_used=tuple(dict.fromkeys(used)),
        providers_skipped=dedupe_skipped(all_skipped),
    )


__all__ = [
    "QualitySource",
    "dedupe_errors",
    "dedupe_skipped",
    "dedupe_throttled",
    "merge_quality",
]
