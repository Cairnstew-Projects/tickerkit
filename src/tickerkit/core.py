"""The orchestrator.

Resolution runs first (providers contribute, highest-priority first), then every
capability fetch runs concurrently. A provider that raises is recorded in
``DataQuality.errors`` and never sinks the snapshot.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any, Literal, Protocol, cast, overload, runtime_checkable

from .cache import Cache, CacheLimits, MemoryCache, NullCache, SQLiteCache
from .capabilities import Capability
from .config import Config
from .history import build_history_consensus, cross_check_references
from .http import HttpClient, RateLimiter
from .models import (
    DERIVATIVE_HISTORY_KINDS,
    DataQuality,
    DerivativesData,
    Discrepancy,
    HistoryAssetMetadata,
    HistoryCoverage,
    HistoryRequest,
    HistoryResult,
    HistorySeries,
    HistoryVenueCoverage,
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
    TickerSnapshot,
    Trade,
    VenueTicker,
    as_utc,
    finite,
    utcnow,
)
from .normalise import epoch_s_to_utc, parse_iso
from .providers import registry
from .providers.base import Provider, ProviderContext, classify_error
from .reconcile import apply_consensus
from .resolve import ResolvedAsset, initial_asset


class TickerKit:
    """Fetches and assembles :class:`TickerSnapshot` objects."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        cache: Cache | None = None,
        providers: tuple[type[Provider], ...] | None = None,
    ) -> None:
        self.config = config or Config.from_env()
        if cache is not None:
            self.cache = cache
        elif self.config.cache_path is not None:
            self.cache = SQLiteCache(
                self.config.cache_path,
                limits=CacheLimits(
                    max_entries=self.config.cache_max_entries,
                    max_bytes=self.config.cache_max_bytes,
                ),
            )
        elif self.config.cache_enabled:
            self.cache = MemoryCache()
        else:
            self.cache = NullCache()
        self._providers = providers
        #: One rate limiter per (provider, rpm), shared by every call this instance makes.
        #:
        #: A limiter is a token bucket over *wall-clock time for that provider*, so it is
        #: only meaningful if it outlives a single fetch. Building one per call would make
        #: N concurrent tickers behave like N independent clients, each entitled to the
        #: full rpm — the exact way a batch gets an IP range throttled. Sharing means the
        #: provider's documented limit is the budget for the whole batch, and the batch
        #: simply queues inside it. Keyed on rpm as well as name so a per-call override
        #: that changes the limit gets its own bucket rather than inheriting a stale one.
        self._limiters: dict[tuple[str, int], RateLimiter] = {}

    def _limiter_for(self, cls: type[Provider], config: Config) -> RateLimiter | None:
        """The shared rate limiter for ``cls``, or ``None`` if it manages its own.

        ccxt is excluded: it manages request weight internally via ``enableRateLimit``.
        """
        if cls.name == "ccxt":
            return None
        rpm_fn: object = getattr(cls, "rate_limit_rpm", None)
        rpm: object = rpm_fn(config) if callable(rpm_fn) else config.rate_limit_rpm
        resolved = rpm if isinstance(rpm, int) and rpm > 0 else config.rate_limit_rpm
        if resolved <= 0:
            return None
        key = (cls.name, resolved)
        limiter = self._limiters.get(key)
        if limiter is None:
            limiter = RateLimiter(resolved, name=cls.name)
            self._limiters[key] = limiter
        return limiter

    def _provider_classes(self) -> tuple[type[Provider], ...]:
        """The provider set for this instance.

        An explicit set is honoured even when empty — ``providers=()`` means "none", not
        "fall back to the registry". Only ``None`` (the default) selects the registry.
        """
        return self._providers if self._providers is not None else registry()

    def _make_providers(
        self,
        config: Config,
        http: HttpClient,
        capability: Capability | None = None,
    ) -> tuple[dict[str, ProviderContext], dict[str, Provider], list[SkippedProvider]]:
        """Instantiate the providers that can serve ``capability`` (all when ``None``).

        Every orchestration path needs the same three things: a context with its own
        per-source HTTP view, the provider instance, and the list of providers skipped
        because they are unavailable. Keeping that construction in one place means the
        resolver, snapshot and history paths cannot drift apart.
        """
        contexts: dict[str, ProviderContext] = {}
        providers: dict[str, Provider] = {}
        skipped: list[SkippedProvider] = []
        for cls in self._provider_classes():
            if capability is not None and capability not in cls.supports:
                continue
            ok, reason = cls.available(config)
            if not ok:
                skipped.append(
                    SkippedProvider(provider=cls.name, reason=reason or "unavailable")
                )
                continue
            context = ProviderContext(
                config=config,
                # A per-provider view over the shared transport: the throttle circuit
                # breaker is per-source, so CoinGecko being exhausted must not stop
                # DefiLlama or the exchanges from answering.
                http=http.view(cls.name),
                cache=self.cache,
                limiter=self._limiter_for(cls, config),
            )
            contexts[cls.name] = context
            providers[cls.name] = cls(context)
        return contexts, providers, skipped

    # -- public API -------------------------------------------------------------------

    async def get_ticker(self, ticker: str, **overrides: Any) -> TickerSnapshot:
        """Build a complete snapshot for ``ticker``. This is the async core."""
        config = self._config_for(overrides)
        async with HttpClient(config=config) as http:
            return await self._assemble(ticker, config, http, overrides)

    def _config_for(self, overrides: dict[str, Any]) -> Config:
        """The effective config for one call: the instance default plus per-call overrides."""
        return self.config.with_overrides(
            quote_currency=_upper(overrides.get("quote_currency")),
            exchanges=_as_tuple(overrides.get("exchanges")),
            perp_exchanges=_as_tuple(overrides.get("perp_exchanges")),
            outlier_pct=_as_float(overrides.get("outlier_pct")),
            stale_seconds=_as_float(overrides.get("stale_seconds")),
        )

    @overload
    async def get_tickers(
        self,
        tickers: Iterable[str],
        *,
        concurrency: int | None = None,
        return_exceptions: Literal[False] = False,
        **overrides: Any,
    ) -> list[TickerSnapshot]: ...

    @overload
    async def get_tickers(
        self,
        tickers: Iterable[str],
        *,
        concurrency: int | None = None,
        return_exceptions: Literal[True],
        **overrides: Any,
    ) -> list[TickerSnapshot | BaseException]: ...

    async def get_tickers(
        self,
        tickers: Iterable[str],
        *,
        concurrency: int | None = None,
        # The overloads above are the contract callers see; this signature is internal
        # and only has to be wide enough to hold either branch.
        return_exceptions: bool = False,
        **overrides: Any,
    ) -> Any:
        """Build snapshots for many tickers concurrently, without multiplying the quota.

        The point of this method is that adding tickers adds *concurrency*, never request
        rate. Three things make that true, and all three are shared across the batch:

        * one HTTP client, so every ticker uses the same connection pool and the same
          safety-net limiter;
        * one rate limiter per provider (see :meth:`_limiter_for`), so N tickers still draw
          from the provider's documented requests-per-minute rather than N times it;
        * one circuit breaker per source, so once a source genuinely answers 429 the
          remaining tickers short-circuit instantly instead of each spending its own retry
          budget collecting a copy of the same 429.

        ``concurrency`` bounds how many snapshots are *assembled* at once (default
        ``config.max_concurrency``). It is a socket/pressure knob, not a rate knob —
        raising it makes a batch finish sooner at the same requests per minute.

        Results come back in the order given, one per input element, duplicates included:
        a ticker string repeated in the input is fetched **once** and the same snapshot
        returned for each occurrence, so a long watchlist cannot pay twice for one asset.
        Deduplication is on the exact string — ``"BTC"`` and ``"btc"`` are two requests,
        because folding them would silently answer the second with the first one's data.

        Like :meth:`get_ticker`, a provider failure is recorded inside the snapshot's
        ``DataQuality`` rather than raised. ``return_exceptions`` applies only to a
        failure of the whole snapshot (a bad override, say), and defaults to ``False``
        to match :func:`asyncio.gather`.
        """
        wanted = [str(t) for t in tickers]
        if not wanted:
            return []

        limit = _as_int(concurrency) or max(1, self.config.max_concurrency)
        config = self._config_for(overrides)
        sem = asyncio.Semaphore(limit)

        # One task per *distinct* ticker, mapped back onto the caller's ordering. Folding
        # duplicates here rather than after the fact means the second "BTC" neither waits
        # on a semaphore slot nor re-spends the provider's quota.
        tasks: dict[str, asyncio.Task[TickerSnapshot]] = {}

        async with HttpClient(config=config) as http:

            async def one(ticker: str) -> TickerSnapshot:
                async with sem:
                    return await self._assemble(ticker, config, http, overrides)

            for ticker in dict.fromkeys(wanted):
                tasks[ticker] = asyncio.create_task(one(ticker))

            try:
                gathered = await asyncio.gather(*tasks.values(), return_exceptions=True)
            finally:
                # If this batch is cancelled, `gather` cancels the children but may return
                # before they have finished unwinding. Awaiting them again here means no
                # task is still in flight when the client below is closed — otherwise a
                # cancelled batch can leave a provider issuing a request against a
                # connection pool that has already been torn down.
                await asyncio.gather(*tasks.values(), return_exceptions=True)

        by_ticker = dict(zip(tasks, gathered, strict=True))
        out: list[TickerSnapshot | BaseException] = [by_ticker[t] for t in wanted]

        if return_exceptions:
            return out
        for item in out:
            if isinstance(item, BaseException):
                raise item
        return cast("list[TickerSnapshot]", out)

    async def get_history(
        self,
        ticker: str,
        *,
        timeframe: str = "1d",
        start: datetime | str | int | float | None = None,
        end: datetime | str | int | float | None = None,
        limit: int | None = None,
        include_derivatives: bool = False,
        **overrides: Any,
    ) -> HistoryResult:
        """Build a deep, cross-referenced history series for ``ticker``.

        The shape mirrors :meth:`get_ticker`: the ticker is resolved first (identically,
        reusing every resolver), then each history-capable provider is asked for the same
        window concurrently. Dissimilarities are surfaced, not hidden — a series says how
        much of the window it covers, and the consensus says which venues it trusted.

        ``start``/``end`` accept a ``datetime``, an ISO-8601 string, or an epoch (seconds
        or milliseconds). ``start`` is the one that matters for depth: without it a
        provider returns its most recent page(s), capped by ``limit``.
        """
        config = self.config.with_overrides(
            quote_currency=_upper(overrides.get("quote_currency")),
            exchanges=_as_tuple(overrides.get("exchanges")),
            perp_exchanges=_as_tuple(overrides.get("perp_exchanges")),
        )
        request = HistoryRequest(
            timeframe=timeframe,
            start=_as_datetime(start),
            end=_as_datetime(end),
            limit=_as_int(limit),
            include_derivatives=bool(include_derivatives),
        )
        async with HttpClient(config=config) as http:
            asset, resolution_quality = await self._resolve(ticker, config, http, overrides)
            return await self._assemble_history(
                ticker, config, http, asset, resolution_quality, request
            )

    async def _assemble(
        self,
        ticker: str,
        config: Config,
        http: HttpClient,
        overrides: dict[str, Any],
    ) -> TickerSnapshot:
        asset, quality = await self._resolve(ticker, config, http, overrides)
        contexts, providers, skipped = self._make_providers(config, http)

        # DefiLlama joins on CoinGecko's gecko_id, so hand the resolved id to it.
        if asset.coingecko_id:
            config = replace(config, extra={**config.extra, "coingecko_id": asset.coingecko_id})
            for context in contexts.values():
                context.config = config

        # Every declared capability runs concurrently; failures are collected per call.
        plan: list[tuple[str, Capability]] = [
            (name, capability)
            for name, provider in providers.items()
            for capability in _fetch_plan(provider.supports)
        ]

        try:
            results = await asyncio.gather(
                *(_run_capture(providers[name], cap, asset) for name, cap in plan),
                return_exceptions=True,
            )
        except BaseException:
            await _aclose_providers(providers.values())
            raise

        venues: list[VenueTicker] = []
        orderbooks: list[OrderBook] = []
        trades: list[Trade] = []
        ohlcv: list[OHLCVSeries] = []
        derivatives: list[DerivativesData] = []
        onchain: OnchainData | None = None
        identity: Identity | None = None
        markets: list[Market] = []
        #: Providers that returned at least one usable value, by provider name.
        contributed: set[str] = set()

        for (name, capability), outcome in zip(plan, results, strict=True):
            context = contexts[name]
            if isinstance(outcome, BaseException):
                context.note_error(name, capability, outcome)
                continue
            value = outcome
            if value is None:
                continue
            if _is_empty_value(value):
                continue
            contributed.add(name)
            if capability is Capability.META:
                if isinstance(value, Identity):
                    identity = identity or value
            elif capability is Capability.AGG_MARKET:
                if isinstance(value, Market):
                    markets.append(value)
            elif capability is Capability.VENUE_TICKER:
                venues.extend(cast_tuple(value))
            elif capability is Capability.ORDERBOOK:
                orderbooks.extend(cast_tuple(value))
            elif capability is Capability.TRADES:
                trades.extend(cast_tuple(value))
            elif capability is Capability.OHLCV:
                ohlcv.extend(cast_tuple(value))
            elif capability is Capability.DERIVATIVES:
                derivatives.extend(cast_tuple(value))
            elif capability is Capability.ONCHAIN and isinstance(value, OnchainData):
                onchain = onchain or value

        try:
            # Stamp the result after every fetch has completed. ``generated_at`` is what
            # consumers compare provider timestamps against; using the start time made
            # data fetched during assembly look like it came from the future.
            now = utcnow()
            snapshot = self._build_snapshot(
                config=config,
                query=ticker,
                asset=asset,
                identity=identity,
                markets=markets,
                venues=tuple(venues),
                orderbooks=tuple(orderbooks),
                trades=tuple(trades),
                ohlcv=tuple(ohlcv),
                derivatives=tuple(derivatives),
                onchain=onchain,
                contexts=contexts,
                contributed=contributed,
                resolution_quality=quality,
                skipped=skipped,
                generated_at=now,
            )
            return apply_consensus(snapshot, config, now)
        finally:
            await _aclose_providers(providers.values())

    # -- history ----------------------------------------------------------------------

    async def _assemble_history(
        self,
        ticker: str,
        config: Config,
        http: HttpClient,
        asset: ResolvedAsset,
        resolution_quality: DataQuality,
        request: HistoryRequest,
    ) -> HistoryResult:
        """Fan the request out to every history-capable provider, then cross-reference."""
        contexts, providers, skipped = self._make_providers(
            config, http, Capability.HISTORY
        )

        # DefiLlama joins history on the CoinGecko id, exactly as it does for TVL.
        if asset.coingecko_id:
            config = replace(config, extra={**config.extra, "coingecko_id": asset.coingecko_id})
            for context in contexts.values():
                context.config = config

        try:
            results = await asyncio.gather(
                *(provider.fetch_history(asset, request) for provider in providers.values()),
                return_exceptions=True,
            )
            series: list[HistorySeries] = []
            contributed: set[str] = set()
            derivative_contributed: set[str] = set()
            for name, outcome in zip(providers, results, strict=True):
                context = contexts[name]
                if isinstance(outcome, BaseException):
                    context.note_error(name, Capability.HISTORY, outcome)
                    continue
                provider_series = _as_series(outcome)
                if provider_series:
                    contributed.add(name)
                    series.extend(provider_series)
                    if any(
                        item.kind in DERIVATIVE_HISTORY_KINDS
                        for item in provider_series
                    ):
                        derivative_contributed.add(name)

            if request.include_derivatives:
                derivative_providers: list[str] = []
                for name, provider in providers.items():
                    overrides_method = (
                        type(provider).fetch_derivatives_history
                        is not Provider.fetch_derivatives_history
                    )
                    if provider.supports_derivatives_history or overrides_method:
                        derivative_providers.append(name)
                    elif name not in derivative_contributed:
                        skipped.append(
                            SkippedProvider(
                                provider=name,
                                reason="derivatives history not supported",
                            )
                        )
                if derivative_providers:
                    derivative_outcomes = await asyncio.gather(
                        *(
                            providers[name].fetch_derivatives_history(asset, request)
                            for name in derivative_providers
                        ),
                        return_exceptions=True,
                    )
                    for name, outcome in zip(
                        derivative_providers, derivative_outcomes, strict=True
                    ):
                        context = contexts[name]
                        if isinstance(outcome, BaseException):
                            if classify_error(outcome) == "unsupported":
                                skipped.append(
                                    SkippedProvider(
                                        provider=name,
                                        reason=str(outcome)
                                        or "derivatives history not supported",
                                    )
                                )
                            else:
                                context.note_error(name, Capability.HISTORY, outcome)
                            continue
                        derivative_series = _as_series(outcome)
                        if derivative_series:
                            contributed.add(name)
                            series.extend(derivative_series)

            metadata: HistoryAssetMetadata | None = None
            for name in providers:
                if name not in contributed:
                    continue
                context = contexts[name]
                try:
                    candidate = await providers[name].fetch_history_metadata(asset, request)
                except Exception as exc:
                    context.note_error(name, Capability.HISTORY, exc)
                    continue
                if candidate is None:
                    continue
                if metadata is None:
                    metadata = candidate
                else:
                    # Prefer a block that actually carries a market cap, while filling any
                    # field the earlier block left absent.
                    base = (
                        candidate
                        if metadata.market_cap is None and candidate.market_cap is not None
                        else metadata
                    )
                    fill = candidate if base is metadata else metadata
                    metadata = replace(
                        base,
                        as_of=base.as_of if base.as_of is not None else fill.as_of,
                        market_cap=(
                            base.market_cap if base.market_cap is not None else fill.market_cap
                        ),
                        fdv=base.fdv if base.fdv is not None else fill.fdv,
                        market_cap_series=base.market_cap_series or fill.market_cap_series,
                        provenance=(
                            base.provenance if base.provenance is not None else fill.provenance
                        ),
                    )
        except BaseException:
            await _aclose_providers(providers.values())
            raise

        try:
            return self._build_history_result(
                config=config,
                query=ticker,
                asset=asset,
                request=request,
                series=tuple(series),
                contexts=contexts,
                contributed=contributed,
                resolution_quality=resolution_quality,
                skipped=skipped,
                generated_at=utcnow(),
                asset_metadata=metadata,
            )
        finally:
            await _aclose_providers(providers.values())

    def _build_history_result(
        self,
        *,
        config: Config,
        query: str,
        asset: ResolvedAsset,
        request: HistoryRequest,
        series: tuple[HistorySeries, ...],
        contexts: dict[str, ProviderContext],
        contributed: set[str],
        resolution_quality: DataQuality,
        skipped: list[SkippedProvider],
        generated_at: datetime,
        asset_metadata: HistoryAssetMetadata | None = None,
    ) -> HistoryResult:
        all_provenance = dict(resolution_quality.provenance)
        all_errors: list[ProviderError] = list(resolution_quality.errors)
        all_missing: list[MissingField] = list(resolution_quality.missing)
        all_ambiguities = list(resolution_quality.ambiguities)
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

        # Safety net: a returned series is evidence of a source even if its provider
        # forgot to record provenance, so every series stays traceable.
        recorded = {prov.source for prov in all_provenance.values()}
        for item in series:
            prov = item.provenance
            if prov is not None and prov.source not in recorded:
                all_provenance[f"history:{item.source}"] = prov
                recorded.add(prov.source)

        consensus, discrepancies = build_history_consensus(series, config, request)
        references = tuple(
            s
            for s in series
            if s.kind == "price" and config.is_quote_equivalent(s.quote_currency)
        )
        discrepancies = discrepancies + cross_check_references(
            consensus, references, config.history_discrepancy_pct
        )
        discrepancies = discrepancies + tuple(all_discrepancies)

        # "No series" is not the only way to come back empty: a provider can return a
        # series object with zero candles, only non-positive closes, or candles quoted in
        # a currency this config cannot mix in. Any of those used to slip past this check,
        # so an unusable result reported ``status: "ok"``. A candle counts only when its
        # close is a real price and its quote is equivalent to the requested one.
        has_candles = any(
            config.is_quote_equivalent(item.quote_currency)
            and any(candle.close > 0 for candle in item.candles)
            for item in series
            if item.kind in ("ohlcv", "price")
        )
        if not has_candles:
            all_missing.append(
                _missing(
                    "history",
                    f"no provider returned a usable {request.timeframe} series "
                    "for this asset",
                )
            )
        elif consensus is not None and consensus.coverage is not None:
            # A bounded request that was not fully covered must say so: the whole point
            # of the coverage object is that a short series is never mistaken for a full
            # one.
            bounded = request.start is not None or request.end is not None
            if bounded and not consensus.coverage.complete:
                all_missing.append(
                    _missing("history.coverage", _coverage_reason(consensus.coverage))
                )

        has_derivative_series = any(
            item.kind in DERIVATIVE_HISTORY_KINDS and item.candles for item in series
        )
        if request.include_derivatives and not has_derivative_series:
            all_missing.append(
                _missing(
                    "history.derivatives",
                    "no provider returned derivatives history for this window; "
                    "unsupported providers are listed in providers_skipped",
                )
            )

        if asset_metadata is None:
            asset_metadata = HistoryAssetMetadata(quote_currency=config.quote_currency)
        if asset_metadata.market_cap is None:
            all_missing.append(
                _missing(
                    "history.market_cap",
                    "no history provider returned point-in-time market cap for this "
                    "window; today's snapshot is not attached to a historical as_of",
                )
            )
        if asset_metadata.fdv is None:
            all_missing.append(
                _missing(
                    "history.fdv",
                    "free history providers do not expose point-in-time FDV; left None "
                    "rather than leaking today's snapshot into an as_of result",
                )
            )

        consensus_inputs: set[str] = (
            set(consensus.inputs) if consensus is not None else set()
        )
        venue_coverage = tuple(
            HistoryVenueCoverage(
                source=item.source,
                kind=item.kind,
                candles=len(item.candles),
                first=(
                    item.coverage.first
                    if item.coverage is not None and item.coverage.first is not None
                    else (item.candles[0].timestamp if item.candles else None)
                ),
                last=(
                    item.coverage.last
                    if item.coverage is not None and item.coverage.last is not None
                    else (item.candles[-1].timestamp if item.candles else None)
                ),
                complete=item.coverage.complete if item.coverage is not None else False,
                truncated=item.coverage.truncated if item.coverage is not None else False,
                in_consensus=item.source in consensus_inputs,
                deviation_pct=(
                    consensus.deviations_pct.get(item.source)
                    if consensus is not None
                    else None
                ),
            )
            for item in series
        )

        identity = Identity(
            symbol=asset.symbol,
            name=asset.name,
            coingecko_id=asset.coingecko_id,
            contract_address=asset.contract_address,
            asset_platform_id=asset.asset_platform_id,
        )
        quality = DataQuality(
            provenance=all_provenance,
            errors=_dedupe_errors(all_errors),
            rate_limited=_dedupe_throttled(all_throttled),
            ambiguities=tuple(all_ambiguities),
            discrepancies=tuple(discrepancies),
            missing=tuple(dict.fromkeys(all_missing)),
            providers_used=tuple(dict.fromkeys(used)),
            providers_skipped=_dedupe_skipped(all_skipped),
        )
        return HistoryResult(
            identity=identity,
            request=request,
            data_quality=quality,
            series=series,
            consensus=consensus,
            asset_metadata=asset_metadata,
            venue_coverage=venue_coverage,
            generated_at=generated_at,
            query=query,
        )

    # -- resolution -------------------------------------------------------------------

    async def _resolve(
        self,
        ticker: str,
        config: Config,
        http: HttpClient,
        overrides: dict[str, Any],
    ) -> tuple[ResolvedAsset, DataQuality]:
        """Run every resolver, then merge. First non-empty CoinGecko id wins."""
        asset = initial_asset(ticker, config)
        explicit_id = overrides.get("coingecko_id")
        errors: list[ProviderError] = []
        rate_limited: list[RateLimitInfo] = []
        missing: list[MissingField] = []
        ambiguities: list[Any] = []
        provenance: dict[str, Provenance] = {}
        resolved_any = False

        contexts, resolvers, skipped = self._make_providers(
            config, http, Capability.RESOLVE
        )

        try:
            results = await asyncio.gather(
                *(_run_capture(provider, Capability.RESOLVE, None, query=ticker)
                  for provider in resolvers.values()),
                return_exceptions=True,
            )
        finally:
            await _aclose_providers(resolvers.values())

        contributions: list[tuple[str, ResolvedAsset]] = []
        for name, outcome in zip(resolvers, results, strict=True):
            context = contexts[name]
            if isinstance(outcome, BaseException):
                context.note_error(name, Capability.RESOLVE, outcome)
                continue
            if isinstance(outcome, ResolvedAsset):
                contributions.append((name, outcome))
                provenance.update(context.provenance)
                ambiguities.extend(context.ambiguities)
                missing.extend(context.missing)
                resolved_any = True

        merged = asset
        notes: list[str] = list(asset.notes)

        if explicit_id:
            merged = merged.with_coingecko(str(explicit_id))
            notes.append(f"coingecko id overridden to {explicit_id}")
            resolved_any = True

        for name, contribution in contributions:
            if merged.coingecko_id is None and contribution.coingecko_id:
                merged = merged.with_coingecko(
                    str(contribution.coingecko_id), name=contribution.name
                )
                notes.append(f"coingecko id from {name}")
            if merged.market_cap is None and contribution.market_cap is not None:
                merged = replace(merged, market_cap=contribution.market_cap)
            if contribution.spot_markets and not merged.spot_markets:
                merged = replace(merged, spot_markets=contribution.spot_markets)
            if contribution.derivative_markets and not merged.derivative_markets:
                merged = replace(merged, derivative_markets=contribution.derivative_markets)
            if contribution.defillama_slug and not merged.defillama_slug:
                merged = merged.with_defillama(contribution.defillama_slug)
            notes.extend(contribution.notes)
            if contribution.ambiguities and not merged.ambiguities:
                merged = replace(merged, ambiguities=contribution.ambiguities)

        override_slug = overrides.get("defillama_slug")
        if override_slug:
            merged = merged.with_defillama(str(override_slug))
            notes.append(f"defillama slug overridden to {override_slug}")

        override_base = overrides.get("base_symbol")
        if override_base:
            merged = replace(merged, symbol=str(override_base).upper())
            notes.append(f"base symbol overridden to {override_base}")

        # Resolution-phase failures land in each provider's context, so they have to be
        # collected from there. Reading a local list that nothing ever appends to silently
        # dropped every resolution error, which surfaced as an unidentified asset with a
        # real venue price and zero recorded errors.
        discrepancies: list[Discrepancy] = []
        for context in contexts.values():
            errors.extend(context.errors)
            missing.extend(context.missing)
            # A throttle during resolution is the single most common reason an asset
            # comes back unidentified, so it must reach the snapshot's quality block
            # just as the matching error does.
            rate_limited.extend(context.rate_limited)
            discrepancies.extend(context.discrepancies)

        # Only add the overall "nothing identified this ticker" note when no provider
        # already reported why; otherwise the same fact is recorded twice.
        has_resolve_error = any(e.capability is Capability.RESOLVE for e in errors)
        if not resolved_any and not explicit_id and not has_resolve_error:
            errors.append(
                _resolution_error(ticker, "no provider could identify this ticker")
            )

        merged = replace(merged, notes=tuple(dict.fromkeys(notes)), unresolved=not resolved_any)
        quality = DataQuality(
            provenance=provenance,
            errors=tuple(errors),
            rate_limited=_dedupe_throttled(rate_limited),
            ambiguities=tuple(ambiguities),
            discrepancies=tuple(discrepancies),
            missing=tuple(dict.fromkeys(missing)),
            providers_used=tuple(name for name, _contribution in contributions),
            providers_skipped=tuple(skipped),
        )
        return merged, quality

    # -- assembly ---------------------------------------------------------------------

    def _build_snapshot(
        self,
        *,
        config: Config,
        query: str,
        asset: ResolvedAsset,
        identity: Identity | None,
        markets: list[Market],
        venues: tuple[VenueTicker, ...],
        orderbooks: tuple[OrderBook, ...],
        trades: tuple[Trade, ...],
        ohlcv: tuple[OHLCVSeries, ...],
        derivatives: tuple[DerivativesData, ...],
        onchain: OnchainData | None,
        contexts: dict[str, ProviderContext],
        contributed: set[str],
        resolution_quality: DataQuality,
        skipped: list[SkippedProvider],
        generated_at: Any,
    ) -> TickerSnapshot:
        # The effective config for this call, not the instance default: per-call
        # overrides such as quote_currency="EUR" must be reflected in the snapshot,
        # otherwise the market claims a currency the venues were not fetched in.
        quote = config.quote_currency

        identity = identity or Identity(
            symbol=asset.symbol,
            name=asset.name,
            coingecko_id=asset.coingecko_id,
            contract_address=asset.contract_address,
            asset_platform_id=asset.asset_platform_id,
        )
        # Merge aggregator markets field by field: every provider is consulted in
        # priority order, and a field that is None in the primary source is filled from
        # the next one that publishes it. Provenance records the winning source per field
        # rather than merely which providers answered.
        market, market_provenance = _merge_markets(
            markets, quote, resolution_quality.provenance
        )
        aggregator_discrepancies = _aggregator_disagreements(
            markets, config.aggregator_check_pct
        )
        coherence_discrepancies = _market_coherence_discrepancies(market_provenance)

        all_provenance = dict(market_provenance)
        all_errors: list[ProviderError] = list(resolution_quality.errors)
        all_missing: list[MissingField] = list(resolution_quality.missing)
        all_ambiguities = list(resolution_quality.ambiguities)
        all_throttled: list[RateLimitInfo] = list(resolution_quality.rate_limited)
        all_discrepancies: list[Discrepancy] = list(resolution_quality.discrepancies)
        all_skipped: list[SkippedProvider] = [
            *resolution_quality.providers_skipped,
            *skipped,
        ]
        # ``providers_used`` means "contributed at least one usable value", not
        # "was constructed". A provider that errored on every capability is not used.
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

        quality = DataQuality(
            provenance=all_provenance,
            errors=_dedupe_errors(all_errors),
            rate_limited=_dedupe_throttled(all_throttled),
            ambiguities=tuple(all_ambiguities),
            discrepancies=(
                *all_discrepancies,
                *aggregator_discrepancies,
                *coherence_discrepancies,
            ),
            missing=tuple(dict.fromkeys(all_missing)),
            providers_used=tuple(dict.fromkeys(used)),
            providers_skipped=_dedupe_skipped(all_skipped),
        )

        # ``market.price`` is final only after venue reconciliation runs; the missing-
        # price explanation is added there so a venue-only snapshot is not marked as
        # priceless before the consensus has been computed.

        # Whatever route the snapshot took, an unidentified asset must say so. Without
        # this a transient provider hiccup could yield a snapshot with a price (from the
        # exchange-only path) and no indication that the asset itself was never resolved.
        if identity.coingecko_id is None and not any(
            m.field == "identity.coingecko_id" for m in quality.missing
        ):
            quality = replace(
                quality,
                missing=(
                    *quality.missing,
                    _missing(
                        "identity.coingecko_id",
                        f"no aggregator identified {query!r}; the price below comes from "
                        "exchange data only and may belong to a different asset sharing "
                        "this ticker",
                    ),
                ),
            )

        return TickerSnapshot(
            identity=identity,
            market=market,
            venues=venues,
            orderbooks=orderbooks,
            trades=trades,
            ohlcv=ohlcv,
            derivatives=derivatives,
            onchain=onchain,
            data_quality=quality,
            generated_at=generated_at,
            query=query,
        )


# --------------------------------------------------------------------------- helpers

#: Capabilities actually fetched by the orchestrator, in a stable order. This is the
#: single source of truth for both the ordering and the exported set.
_ORDER: tuple[Capability, ...] = (
    Capability.META,
    Capability.AGG_MARKET,
    Capability.VENUE_TICKER,
    Capability.ORDERBOOK,
    Capability.TRADES,
    Capability.OHLCV,
    Capability.DERIVATIVES,
    Capability.ONCHAIN,
)

#: Set form of :data:`_ORDER`, kept for callers that only need membership.
capability_set: frozenset[Capability] = frozenset(_ORDER)

#: Maps a capability onto the provider method implementing it.
_METHODS: dict[Capability, str] = {
    Capability.META: "fetch_identity",
    Capability.AGG_MARKET: "fetch_market",
    Capability.VENUE_TICKER: "fetch_venue_tickers",
    Capability.ORDERBOOK: "fetch_orderbooks",
    Capability.TRADES: "fetch_trades",
    Capability.OHLCV: "fetch_ohlcv",
    Capability.DERIVATIVES: "fetch_derivatives",
    Capability.ONCHAIN: "fetch_onchain",
}


def _fetch_plan(supported: frozenset[Capability]) -> list[Capability]:
    return [c for c in _ORDER if c in supported]


async def _run_capture(
    provider: Provider, capability: Capability, asset: Any, *, query: str | None = None
) -> Any:
    """Invoke one capability, letting exceptions propagate to the caller to record."""
    if capability is Capability.RESOLVE:
        return await provider.resolve(query or "")
    method = getattr(provider, _METHODS[capability])
    return await method(asset)


def cast_tuple(value: object) -> tuple[Any, ...]:
    """Defensive: a provider returning a bare object should not sink the snapshot."""
    out: tuple[object, ...]
    if isinstance(value, tuple):
        out = cast("tuple[object, ...]", value)
    elif isinstance(value, list):
        out = tuple(cast("list[object]", value))
    else:
        out = ()
    return out


def _resolution_error(ticker: str, message: str) -> ProviderError:
    return ProviderError(
        provider="resolve",
        capability=Capability.RESOLVE,
        exception_type="ResolutionError",
        message=f"{ticker!r}: {message}",
        kind="resolution",
    )


def _missing(field_name: str, reason: str) -> MissingField:
    return MissingField(field=field_name, reason=reason)


def _upper(value: object) -> str | None:
    return str(value).upper() if isinstance(value, str) and value else None


@runtime_checkable
class _Closable(Protocol):
    """A provider that owns resources needing explicit teardown."""

    async def aclose(self) -> None: ...


async def _aclose_providers(providers: Iterable[Provider]) -> None:
    """Close provider-held resources (ccxt keeps aiohttp sessions open)."""
    for provider in providers:
        if not isinstance(provider, _Closable):
            continue
        # Teardown failures must never mask a successfully assembled snapshot.
        with contextlib.suppress(Exception):
            await provider.aclose()


def _dedupe_throttled(items: list[RateLimitInfo]) -> tuple[RateLimitInfo, ...]:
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


def _dedupe_skipped(items: list[SkippedProvider]) -> tuple[SkippedProvider, ...]:
    """Drop duplicate (provider, reason) skip records, preserving order."""
    seen: set[tuple[str, str]] = set()
    out: list[SkippedProvider] = []
    for item in items:
        key = (item.provider, item.reason)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return tuple(out)


def _dedupe_errors(items: list[ProviderError]) -> tuple[ProviderError, ...]:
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


def _as_tuple(value: object) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = tuple(p.strip() for p in value.split(",") if p.strip())
        return parts or None
    if isinstance(value, (list, tuple)):
        entries = cast("Sequence[object]", value)
        return tuple(str(v) for v in entries)
    return None


def _as_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _as_int(value: object) -> int | None:
    """A positive integer, or ``None`` (bad/absent limits are ignored, not guessed)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        return int(value) if value > 0 else None
    return None


def _as_datetime(value: object) -> datetime | None:
    """Coerce a datetime, ISO-8601 string, or epoch (seconds or milliseconds) to UTC."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return as_utc(value)
    if isinstance(value, (int, float)):
        epoch = float(value)
        if epoch > 100_000_000_000:  # a millisecond epoch, not seconds
            epoch /= 1000.0
        return epoch_s_to_utc(epoch)
    if isinstance(value, str):
        return parse_iso(value)
    return None


def _as_series(value: object) -> tuple[HistorySeries, ...]:
    """Defensive: a provider returning a bare object must not sink the result."""
    if not isinstance(value, (tuple, list)):
        return ()
    entries = cast("Sequence[object]", value)
    return tuple(item for item in entries if isinstance(item, HistorySeries))


def _coverage_reason(coverage: HistoryCoverage) -> str:
    """A one-line explanation of why a history window is not fully covered."""
    parts: list[str] = []
    if coverage.truncated:
        parts.append("a provider cap stopped the walk early")
    if coverage.gaps:
        parts.append(f"{len(coverage.gaps)} interior gap(s)")
    if coverage.missing:
        parts.append(f"{coverage.missing} interval(s) missing")
    if coverage.note:
        parts.append(coverage.note)
    detail = "; ".join(parts) or "the requested window is not fully covered"
    first = coverage.first.isoformat() if coverage.first else "?"
    last = coverage.last.isoformat() if coverage.last else "?"
    return f"requested window not fully covered: {detail} (covered {first} .. {last})"


def _is_empty_value(value: object) -> bool:
    """True for an empty tuple/list, which is a provider's "nothing to report"."""
    return isinstance(value, (tuple, list)) and not value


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
    values.setdefault(
        "consensus_inputs", markets[0].consensus_inputs if markets else 0
    )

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


__all__ = ["TickerKit", "capability_set"]