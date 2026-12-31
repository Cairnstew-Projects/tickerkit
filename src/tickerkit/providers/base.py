"""The provider contract.

A provider declares which :class:`~tickerkit.capabilities.Capability` values it implements
and implements only those methods. The orchestrator introspects ``supports`` and never
calls a method a provider did not claim, so adding a provider requires no orchestrator
change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, ClassVar

from ..cache import Cache, CacheWithAge
from ..capabilities import Capability
from ..config import Config
from ..errors import RateLimitExceeded, UnsupportedCapability
from ..models import (
    Ambiguity,
    DerivativesData,
    Discrepancy,
    HistoryAssetMetadata,
    HistoryRequest,
    HistorySeries,
    Identity,
    Market,
    MissingField,
    OHLCVSeries,
    OnchainData,
    OrderBook,
    Provenance,
    ProviderError,
    RateLimitInfo,
    SkippedProvider,
    Trade,
    VenueTicker,
    utcnow,
)
from ..resolve import ResolvedAsset

if True:  # pragma: no cover - import alias keeps the cycle explicit and typed
    from ..http import HttpClient


#: Exception class names that mean "this venue/metric is not offered", not "the provider
#: is broken". Matched by name so this module never has to import ccxt.
_UNSUPPORTED_EXCEPTIONS: frozenset[str] = frozenset(
    {"BadSymbol", "NotSupported", "PermissionDenied", "AuthenticationError", "OnMaintenance"}
)
#: Substrings that mark an answer of "nothing here" rather than a transport failure.
_NO_DATA_MARKERS: tuple[str, ...] = (
    "no data",
    "not found",
    "does not have market",
    "unknown symbol",
    "no result",
)


def classify_error(exc: BaseException) -> str:
    """Coarse kind for a tolerated failure: ``error``/``unsupported``/``no_data``/``throttled``.

    The point is that a pipeline can react without string-matching provider messages, and
    that a snapshot can say *why* a source was absent. Anything unrecognised stays
    ``error`` — the conservative default.
    """
    if isinstance(exc, RateLimitExceeded):
        return "throttled"
    name = type(exc).__name__
    if isinstance(exc, UnsupportedCapability) or name in _UNSUPPORTED_EXCEPTIONS:
        return "unsupported"
    message = str(exc).lower()
    if any(marker in message for marker in _NO_DATA_MARKERS):
        return "no_data"
    return "error"


@dataclass(slots=True)
class ProviderContext:
    """Everything a provider needs, injected by the orchestrator."""

    config: Config
    http: HttpClient
    cache: Cache
    #: Per-provider rate limiter, applied before each HTTP call. Optional because ccxt
    #: manages its own limiting internally.
    limiter: Any | None = None

    provenance: dict[str, Provenance] = field(default_factory=dict)
    errors: list[ProviderError] = field(default_factory=list)
    #: Throttled calls, recorded separately so `DataQuality.rate_limited` can be
    #: consulted without inspecting exception types.
    rate_limited: list[RateLimitInfo] = field(default_factory=list)
    missing: list[MissingField] = field(default_factory=list)
    ambiguities: list[Ambiguity] = field(default_factory=list)
    #: Structural problems noticed while parsing a response (bad bars, crossed quotes).
    #: Merged into ``DataQuality.discrepancies`` by the orchestrator.
    discrepancies: list[Discrepancy] = field(default_factory=list)
    #: Optional sub-capabilities this provider could not serve (e.g. an exchange with no
    #: historical funding feed). Merged into ``DataQuality.providers_skipped``.
    skipped: list[SkippedProvider] = field(default_factory=list)

    def record(self, key: str, provenance: Provenance) -> None:
        """Record provenance for a field group."""
        self.provenance[key] = provenance

    def note_missing(self, field_name: str, reason: str) -> None:
        """Explain a ``None`` so it is never mistaken for a real zero."""
        self.missing.append(MissingField(field=field_name, reason=reason))

    def note_skipped(self, provider: str, reason: str) -> None:
        """Record a capability that is unsupported rather than broken."""
        self.skipped.append(SkippedProvider(provider=provider, reason=reason))

    def note_discrepancy(
        self,
        *,
        kind: str,
        detail: str,
        left_source: str,
        left_value: float | None = None,
        right_source: str | None = None,
        right_value: float | None = None,
        deviation_pct: float | None = None,
    ) -> None:
        """Record a data-quality problem found while parsing a provider response.

        Used for malformed-but-tolerable input (e.g. invalid OHLC bars), so the snapshot
        can degrade its trust verdict instead of passing the value through silently.
        """
        self.discrepancies.append(
            Discrepancy(
                kind=kind,
                detail=detail,
                left_source=left_source,
                left_value=left_value,
                right_source=right_source,
                right_value=right_value,
                deviation_pct=deviation_pct,
            )
        )

    def note_error(
        self, provider: str, capability: Capability, exc: BaseException
    ) -> ProviderError:
        """Record a tolerated failure and return it."""
        message = str(exc) or repr(exc)
        err = ProviderError(
            provider=provider,
            capability=capability,
            exception_type=type(exc).__name__,
            message=message,
            kind=classify_error(exc),
        )
        self.errors.append(err)
        if isinstance(exc, RateLimitExceeded):
            self.rate_limited.append(
                RateLimitInfo(
                    source=exc.source or provider,
                    capability=capability,
                    message=message,
                    retry_after=exc.retry_after,
                    limit=exc.limit,
                    remaining=exc.remaining,
                    remedy=exc.hint,
                    suppressed=exc.suppressed,
                )
            )
        return err

    async def throttle(self) -> None:
        """Wait for this provider's rate-limit slot, if one is configured."""
        if self.limiter is not None:
            await self.limiter.acquire()

    async def get_json(self, url: str, *, headers: dict[str, str] | None = None) -> Any:
        """GET JSON after waiting for this provider's rate-limit slot."""
        await self.throttle()
        return await self.http.get_json(url, headers=headers)

    async def cached(self, key: str, ttl: float) -> tuple[Any | None, bool, float | None]:
        """Return ``(value, was_cached, age_seconds)`` from the TTL cache.

        ``age_seconds`` is the time since the value was stored, when the cache can
        report it (:class:`~tickerkit.cache.CacheWithAge`); otherwise ``None``. Providers
        use it so a cached response does not pretend to have been fetched just now.
        """
        if isinstance(self.cache, CacheWithAge):
            value, age = await self.cache.get_meta(key)
            return value, value is not None, age if value is not None else None
        value = await self.cache.get(key)
        return value, value is not None, None

    async def remember(self, key: str, value: Any, ttl: float | None = None) -> None:
        """Store a value in the TTL cache."""
        await self.cache.set(key, value, self.config.cache_ttl if ttl is None else ttl)


class Provider:
    """Base class for all data providers.

    Deliberately *not* an ``abc.ABC``: every capability hook has a working no-op
    default, so a provider only overrides what it actually supports. Capability
    enforcement lives in ``supports`` and in the orchestrator, which never calls a
    method outside that set.
    """

    #: Stable identifier used in provenance and error records.
    name: ClassVar[str] = "provider"

    #: Capabilities this provider implements. Subclasses must narrow this.
    supports: ClassVar[frozenset[Capability]] = frozenset()

    #: Whether :meth:`fetch_derivatives_history` is implemented. Providers without a
    #: derivatives history feed are recorded as skipped when the option is requested.
    supports_derivatives_history: ClassVar[bool] = False

    def __init__(self, context: ProviderContext) -> None:
        self.ctx = context

    @classmethod
    def available(cls, config: Config) -> tuple[bool, str | None]:
        """Whether this provider can run, and the reason if it cannot.

        Default: always available. Override to gate on credentials (e.g. CMC).
        """
        return True, None

    # -- capability hooks; default no-ops so partial implementations stay short ----------

    async def resolve(self, query: str) -> ResolvedAsset | None:
        return None

    async def fetch_identity(self, asset: ResolvedAsset) -> Identity | None:
        return None

    async def fetch_market(self, asset: ResolvedAsset) -> Market | None:
        return None

    async def fetch_venue_tickers(self, asset: ResolvedAsset) -> tuple[VenueTicker, ...]:
        return ()

    async def fetch_orderbooks(self, asset: ResolvedAsset) -> tuple[OrderBook, ...]:
        return ()

    async def fetch_trades(self, asset: ResolvedAsset) -> tuple[Trade, ...]:
        return ()

    async def fetch_ohlcv(self, asset: ResolvedAsset) -> tuple[OHLCVSeries, ...]:
        return ()

    async def fetch_history(
        self, asset: ResolvedAsset, request: HistoryRequest
    ) -> tuple[HistorySeries, ...]:
        """Deep, windowed series for :meth:`tickerkit.TickerKit.get_history`.

        Unlike :meth:`fetch_ohlcv`, this is only called for an explicit history request,
        so a provider may paginate and spend many upstream calls. Each returned series
        must carry a :class:`~tickerkit.models.HistoryCoverage` built with
        ``tickerkit.history.build_coverage`` so truncation is never silent.
        """
        return ()

    async def fetch_derivatives_history(
        self, asset: ResolvedAsset, request: HistoryRequest
    ) -> tuple[HistorySeries, ...]:
        """Optional per-interval derivatives series for :meth:`get_history`.

        Returns :class:`~tickerkit.models.HistorySeries` values whose ``kind`` is one of
        :data:`~tickerkit.models.DERIVATIVE_HISTORY_KINDS`. Providers that do not set
        ``supports_derivatives_history`` are skipped and noted rather than failing the
        ordinary price history request.
        """
        return ()

    async def fetch_history_metadata(
        self, asset: ResolvedAsset, request: HistoryRequest
    ) -> HistoryAssetMetadata | None:
        """Point-in-time asset metadata (e.g. market cap) for the same history window.

        Implementations must derive values from the requested window only; a live
        snapshot is today's data and must never be attached to a historical ``as_of``
        result. Missing values stay ``None`` and are explained by the orchestrator.
        """
        return None

    async def fetch_derivatives(self, asset: ResolvedAsset) -> tuple[DerivativesData, ...]:
        return ()

    async def fetch_onchain(self, asset: ResolvedAsset) -> OnchainData | None:
        return None


def cache_fetched_at(age_seconds: float | None) -> datetime | None:
    """Original fetch time implied by a cache age, or ``None`` when unknown.

    A cache hit must not claim ``fetched_at`` is now: that field means "when tickerkit
    retrieved the data", and the whole point of recording the age is to preserve it.
    """
    if age_seconds is None:
        return None
    return utcnow() - timedelta(seconds=age_seconds)


def provenance_for(
    *,
    source: str,
    capability: Capability,
    fetched_at: datetime | None = None,
    exchange_timestamp: datetime | None = None,
    url: str | None = None,
    cached: bool = False,
    cache_age_seconds: float | None = None,
    notes: tuple[str, ...] = (),
) -> Provenance:
    """Build a :class:`Provenance` with sane defaults."""
    return Provenance(
        source=source,
        capability=capability,
        fetched_at=fetched_at or utcnow(),
        exchange_timestamp=exchange_timestamp,
        url=url,
        cached=cached,
        cache_age_seconds=cache_age_seconds,
        notes=notes,
    )


__all__ = ["Provider", "ProviderContext", "cache_fetched_at", "provenance_for"]