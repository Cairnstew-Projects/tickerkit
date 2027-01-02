"""Command-line interface.

    tickerkit BTC --json
    tickerkit ETH --summary
    tickerkit BTC --frames ohlcv venues
    tickerkit BTC ETH SOL --metrics
    tickerkit BTC ETH SOL --csv

More than one ticker is fetched concurrently under a shared rate limit, so a watchlist
costs the same requests-per-minute as a single ticker.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

from . import __version__, aget_history, aget_tickers
from .cache import CacheLimits, SQLiteCache
from .config import Config
from .models import HistoryResult, TickerSnapshot, jsonify
from .providers import registry
from .render import (
    _validate_sections,
    flat_metrics,
    history_flat_metrics,
    history_summary_block,
    history_to_records,
    render_history_markdown,
    render_history_report,
    render_markdown,
    render_report,
    rows_to_csv,
    table,
)


def _section_list(value: str) -> tuple[str, ...]:
    """Parse a comma-separated ``--sections`` value into section names."""
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError("give at least one section name")
    return names


def _finite_float(value: str) -> float:
    """Parse a finite float for CLI options shared across commands."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from exc
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite number")
    return parsed


def _positive_float(value: str) -> float:
    """Parse a finite, strictly positive float for CLI options like ``--timeout``."""
    parsed = _finite_float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than 0")
    return parsed


def _non_negative_float(value: str) -> float:
    """Parse a finite, non-negative float for threshold options."""
    parsed = _finite_float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than or equal to 0")
    return parsed


def _positive_int(value: str) -> int:
    """Parse a strictly positive integer for count/limit options."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be an integer greater than 0")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tickerkit",
        description="Fetch a complete, provenance-tracked snapshot for a crypto ticker.",
    )
    parser.add_argument(
        "ticker", nargs="*", metavar="TICKER", help="e.g. BTC, ETH, SOL, BTC/USDT"
    )
    parser.add_argument(
        "--tickers-file",
        default=None,
        metavar="PATH",
        help=(
            "read additional tickers from a file (or '-' for stdin), one per line "
            "(blank lines and # comments ignored)"
        ),
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="fetch a deep, cross-referenced history series instead of a snapshot",
    )
    parser.add_argument(
        "--timeframe", default="1d", help="history interval, e.g. 1h, 4h, 1d, 1w (default 1d)"
    )
    parser.add_argument(
        "--derivatives",
        action="store_true",
        help=(
            "with --history, also fetch per-interval funding-rate, funding-interval "
            "and open-interest history"
        ),
    )
    parser.add_argument(
        "--start", default=None, help="history window start (ISO-8601 date or epoch seconds)"
    )
    parser.add_argument(
        "--end", default=None, help="history window end (ISO-8601 date or epoch seconds)"
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="maximum candles in the history series",
    )
    parser.add_argument("--json", action="store_true", help="print the full JSON snapshot")
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="print one compact JSON object per ticker (newline-delimited JSON)",
    )
    parser.add_argument("--summary", action="store_true", help="print a short digest (default)")
    parser.add_argument(
        "--report",
        action="store_true",
        help="print the full human-readable report (summary, venues, quality, ...)",
    )
    parser.add_argument(
        "--markdown", action="store_true", help="print the report as a fenced markdown block"
    )
    parser.add_argument(
        "--sections",
        type=_section_list,
        default=None,
        metavar="NAMES",
        help=(
            "comma-separated sections for --report/--markdown, e.g. summary,venues; "
            "history uses summary,sources,consensus,derivatives,quality,provenance "
            "(default: every section that format normally prints)"
        ),
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="print one flat JSON row of scalar metrics (for pipelines)",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help=(
            "print CSV: one flat metrics row per snapshot, or the history consensus "
            "candles (or every source candle when there is no consensus)"
        ),
    )
    parser.add_argument(
        "--frames",
        nargs="*",
        metavar="NAME",
        help="print the named pandas DataFrames (venues, trades, ohlcv, orderbook, derivatives)",
    )
    parser.add_argument("--quote", default=None, help="quote currency (default USD)")
    parser.add_argument(
        "--exchanges", default=None, help="comma-separated ccxt ids to query"
    )
    parser.add_argument(
        "--perp-exchanges", default=None, help="comma-separated ccxt ids for derivatives"
    )
    parser.add_argument("--coingecko-id", default=None, help="force a CoinGecko id")
    parser.add_argument("--defillama-slug", default=None, help="force a DefiLlama slug")
    parser.add_argument(
        "--outlier-pct",
        type=_non_negative_float,
        default=None,
        help="outlier threshold, percent",
    )
    parser.add_argument(
        "--stale-seconds",
        type=_non_negative_float,
        default=None,
        help="staleness threshold, seconds",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=None,
        metavar="SECONDS",
        help="per-request HTTP timeout in seconds (default 15, or TICKERKIT_HTTP_TIMEOUT)",
    )
    parser.add_argument("--no-cache", action="store_true", help="bypass the TTL cache")
    parser.add_argument(
        "--cache-path",
        default=None,
        metavar="PATH",
        help="persist the provider cache to this SQLite file (git-trackable)",
    )
    parser.add_argument(
        "--concurrency",
        type=_positive_int,
        default=None,
        metavar="N",
        help="how many tickers to fetch at once (default 8, or TICKERKIT_MAX_CONCURRENCY)",
    )
    parser.add_argument(
        "--show-errors",
        action="store_true",
        help="print tolerated provider errors and missing-field explanations",
    )
    parser.add_argument(
        "--fail-on-degraded",
        action="store_true",
        help="exit non-zero if any result is not clean (status != 'ok'), not just priceless",
    )
    parser.add_argument("--version", action="version", version=f"tickerkit {__version__}")
    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    """Environment config plus the CLI flags that override it."""
    config = Config.from_env()
    overrides: dict[str, object] = {}
    if args.no_cache:
        overrides["cache_enabled"] = False
    if args.cache_path is not None:
        overrides["cache_path"] = Path(args.cache_path)
    if args.timeout is not None:
        overrides["http_timeout"] = args.timeout
    return config.with_overrides(**overrides) if overrides else config


async def _fetch(args: argparse.Namespace) -> list[TickerSnapshot]:
    """Every requested ticker, fetched as one concurrent batch.

    One batch rather than N calls is deliberate: the batch shares a single connection
    pool and a single rate limiter per provider, so the upstream sees the same
    requests-per-minute no matter how many tickers were asked for.
    """
    config = _config_from_args(args)
    return await aget_tickers(
        args.ticker, config=config, concurrency=args.concurrency, **_overrides(args)
    )


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "quote_currency": args.quote,
        "exchanges": args.exchanges,
        "perp_exchanges": args.perp_exchanges,
        "coingecko_id": args.coingecko_id,
        "defillama_slug": args.defillama_slug,
        "outlier_pct": args.outlier_pct,
        "stale_seconds": args.stale_seconds,
    }


def _check_sections(args: argparse.Namespace) -> int | None:
    """Reject a section list that no output mode would consume."""
    if args.sections is None:
        return None
    # Match the output precedence below: frames, csv and metrics win over
    # report/markdown, so --sections would otherwise be silently ignored.
    reports = (
        args.frames is None
        and not args.csv
        and not args.metrics
        and not args.jsonl
        and (args.report or args.markdown)
    )
    if not reports:
        print(
            "--sections only applies to --report or --markdown output; another output "
            "mode takes precedence",
            file=sys.stderr,
        )
        return 2
    try:
        _validate_sections(args.sections, history=args.history)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    return None


def _with_sections(
    renderer: Any, result: Any, sections: tuple[str, ...] | None
) -> str:
    """Render a report with an explicit section list, or the renderer's default."""
    if sections is None:
        return renderer(result)
    return renderer(result, sections=sections)


def _print_report(renderer: Any, result: Any, sections: tuple[str, ...] | None) -> bool:
    """Print a report, returning False after showing a section-selection error."""
    try:
        print(_with_sections(renderer, result, sections))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return False
    return True


def _print_quality(snapshot: Any) -> None:
    dq = snapshot.data_quality
    if dq.providers_skipped:
        print("\nproviders skipped:", file=sys.stderr)
        for skipped in dq.providers_skipped:
            print(f"  - {skipped.provider}: {skipped.reason}", file=sys.stderr)
    if dq.errors:
        print("\ntolerated errors:", file=sys.stderr)
        for err in dq.errors:
            print(
                f"  - [{err.provider}/{err.capability}] {err.exception_type}: {err.message}",
                file=sys.stderr,
            )
    if dq.missing:
        print("\nmissing data:", file=sys.stderr)
        for item in dq.missing:
            print(f"  - {item.field}: {item.reason}", file=sys.stderr)
    if dq.ambiguities:
        print("\nambiguous symbol — alternatives:", file=sys.stderr)
        for amb in dq.ambiguities[:10]:
            print(
                f"  - {amb.symbol} -> {amb.coingecko_id} ({amb.name})"
                f" mcap={amb.market_cap}",
                file=sys.stderr,
            )
    if dq.discrepancies:
        print("\ndiscrepancies:", file=sys.stderr)
        for disc in dq.discrepancies:
            print(f"  - [{disc.kind}] {disc.detail}", file=sys.stderr)


def _render(frame: Any) -> str:
    """Render a DataFrame for the terminal."""
    return frame.to_string()


def _banner(snapshot: TickerSnapshot, total: int) -> None:
    """Label a snapshot when a batch printed several, so the blocks stay separable.

    Silent for a single ticker: the one-ticker output must stay byte-for-byte what it was
    before multi-ticker support existed.
    """
    if total > 1:
        print(f"===== {snapshot.query} =====")


def _print_frames(frames: dict[str, Any], requested: list[str] | None) -> None:
    """Print the named DataFrames, or all of them when none were named."""
    if not frames:
        print("no tabular data available (see --show-errors)", file=sys.stderr)
    for name in requested or sorted(frames):
        frame = frames.get(name)
        if frame is None:
            print(f"no frame named {name!r}; available: {sorted(frames)}", file=sys.stderr)
            continue
        print(f"\n== {name} ==")
        print(_render(frame))


async def _run_history(args: argparse.Namespace) -> int:
    if len(args.ticker) > 1:
        # History is one window at a time and is the expensive path — a deep backfill can
        # spend dozens of upstream calls per asset. Silently fetching only the first would
        # hide the rest, so say so instead of guessing.
        print(
            "--history takes a single ticker; got "
            f"{len(args.ticker)}. Run them one at a time.",
            file=sys.stderr,
        )
        return 2
    config = _config_from_args(args)
    result: HistoryResult = await aget_history(
        args.ticker[0],
        config=config,
        timeframe=args.timeframe,
        start=args.start,
        end=args.end,
        limit=args.limit,
        include_derivatives=args.derivatives,
        **_overrides(args),
    )

    if args.frames is not None:
        _print_frames(result.to_dataframes(), args.frames)
    elif args.csv:
        records = history_to_records(result)
        rows = records["consensus"] or records["history"]
        if records.get("derivatives"):
            rows = [*rows, *records["derivatives"]]
        print(rows_to_csv(rows), end="")
    elif args.metrics:
        print(json.dumps(jsonify(history_flat_metrics(result)), indent=2, default=str))
    elif args.jsonl:
        print(result.to_json(indent=None))
    elif args.report:
        if not _print_report(render_history_report, result, args.sections):
            return 2
    elif args.markdown:
        if not _print_report(render_history_markdown, result, args.sections):
            return 2
    elif args.json:
        print(result.to_json())
    else:
        print(history_summary_block(result))
        consensus = result.consensus
        if consensus is not None and consensus.deviations_pct:
            worst = max(consensus.deviations_pct.items(), key=lambda kv: kv[1])
            print(f"  spread    widest source deviation: {worst[0]} {worst[1]:.3f}%")

    if args.show_errors:
        _print_quality(result)

    # A history request that returned nothing at all is a failure worth a non-zero exit.
    # ``usable`` also catches a candleless or wholly invalid series, which the new trust
    # verdict marks ``failed`` even though the series list is non-empty.
    if not result.series or not result.data_quality.usable:
        return 1
    # ``--fail-on-degraded`` applies to history too: its trust verdict is the same shape
    # as a snapshot's, so a pipeline must not get an exit 0 for a degraded replay.
    if args.fail_on_degraded and result.data_quality.status != "ok":
        return 1
    return 0


async def _run(args: argparse.Namespace) -> int:
    if (usage_error := _check_sections(args)) is not None:
        return usage_error
    if args.history:
        return await _run_history(args)

    snapshots = await _fetch(args)

    if args.frames is not None:
        for snap in snapshots:
            _banner(snap, len(snapshots))
            _print_frames(snap.to_dataframes(), args.frames)
    elif args.csv:
        # One row per asset, same columns as --metrics. No banners: the output must stay
        # parseable as a single CSV document even for a watchlist.
        print(rows_to_csv([flat_metrics(snap) for snap in snapshots]), end="")
    elif args.metrics:
        # One flat row per asset: the pipeline-friendly shape. A single ticker keeps the
        # bare-object shape so existing one-shot pipelines keep parsing unchanged.
        rows = [jsonify(flat_metrics(snap)) for snap in snapshots]
        print(json.dumps(rows if len(rows) > 1 else rows[0], indent=2, default=str))
    elif args.jsonl:
        # One compact object per line, with no batch banners, so a watchlist streams.
        for snap in snapshots:
            print(snap.to_json(indent=None))
    elif args.report:
        for snap in snapshots:
            _banner(snap, len(snapshots))
            if not _print_report(render_report, snap, args.sections):
                return 2
    elif args.markdown:
        for snap in snapshots:
            _banner(snap, len(snapshots))
            if not _print_report(render_markdown, snap, args.sections):
                return 2
    elif args.json:
        docs = [json.loads(snap.to_json()) for snap in snapshots]
        print(json.dumps(docs if len(docs) > 1 else docs[0], indent=2, default=str))
    else:
        for snap in snapshots:
            _banner(snap, len(snapshots))
            print(snap.summary())
            price_prov = (
                snap.market.provenance.get("market:price")
                or snap.market.provenance.get("market:aggregated_price")
                or snap.market.provenance.get("aggregated")
            )
            if price_prov is not None:
                print(f"  source    {price_prov.source} @ {price_prov.fetched_at.isoformat()}")

    if args.show_errors:
        for snap in snapshots:
            _print_quality(snap)

    # A snapshot with no price at all is a failure worth a non-zero exit. With several
    # tickers the batch fails if *any* of them has no price, so a shell loop over a
    # watchlist still notices the one asset that could not be priced. ``--fail-on-degraded``
    # widens that to the full trust verdict for pipelines that require clean data.
    if any(s.market.price is None for s in snapshots):
        return 1
    if args.fail_on_degraded and any(s.data_quality.status != "ok" for s in snapshots):
        return 1
    return 0


def _provider_rows(config: Config) -> list[dict[str, Any]]:
    """Describe every registered provider's readiness without making a request."""
    rows: list[dict[str, Any]] = []
    for cls in registry():
        available, reason = cls.available(config)
        rpm: int | None
        if cls.name == "ccxt":
            rpm = None
        else:
            rpm_fn: object = getattr(cls, "rate_limit_rpm", None)
            raw_rpm: object = (
                rpm_fn(config) if callable(rpm_fn) else config.rate_limit_rpm
            )
            rpm = (
                raw_rpm
                if isinstance(raw_rpm, int) and raw_rpm > 0
                else config.rate_limit_rpm
            )
        rows.append(
            {
                "name": cls.name,
                "available": available,
                "reason": reason,
                "capabilities": sorted(capability.value for capability in cls.supports),
                "rate_limit_rpm": rpm,
                "derivatives_history": cls.supports_derivatives_history,
            }
        )
    return rows


def _run_providers(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="tickerkit providers",
        description=(
            "List registered providers, whether they are ready, their capabilities "
            "and effective rate limits (no network request)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the provider list as JSON",
    )
    args = parser.parse_args(argv)
    rows = _provider_rows(Config.from_env())
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    table_rows = [
        [
            row["name"],
            "ready" if row["available"] else "skipped",
            "managed" if row["rate_limit_rpm"] is None else str(row["rate_limit_rpm"]),
            ", ".join(row["capabilities"]),
            row["reason"] or "",
        ]
        for row in rows
    ]
    print(table(["provider", "status", "rpm", "capabilities", "detail"], table_rows))
    return 0


def _build_cache_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tickerkit cache",
        description="Inspect and maintain the disk (SQLite) cache.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="stats",
        choices=["stats", "list", "prune", "clear", "vacuum", "delete"],
        help="what to do (default: stats)",
    )
    parser.add_argument(
        "key",
        nargs="?",
        default=None,
        help="entry key to remove (with 'delete'; see 'cache list')",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="cache file (default: TICKERKIT_CACHE_PATH env or tickerkit_cache.sqlite3)",
    )
    parser.add_argument(
        "--older-than",
        type=_non_negative_float,
        default=None,
        metavar="SECONDS",
        help=(
            "with 'prune', also drop entries older than this many seconds, including "
            "immortal (ttl=-1) saved queries"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the resulting cache stats as JSON instead of the human summary",
    )
    return parser


def _run_cache(argv: list[str]) -> int:
    args = _build_cache_parser().parse_args(argv)
    if args.action == "delete" and args.key is None:
        print(
            "cache delete requires a KEY; list keys with 'tickerkit cache list'",
            file=sys.stderr,
        )
        return 2
    if args.key is not None and args.action != "delete":
        print("a KEY only applies to 'cache delete'", file=sys.stderr)
        return 2
    config = Config.from_env()
    path = args.path or config.cache_path or "tickerkit_cache.sqlite3"
    cache = SQLiteCache(
        path=path,
        limits=CacheLimits(
            max_entries=config.cache_max_entries,
            max_bytes=config.cache_max_bytes,
        ),
    )
    try:
        if args.action == "clear":
            asyncio.run(cache.clear())
        elif args.action == "vacuum":
            cache.vacuum()
        elif args.action == "prune":
            cache.prune(older_than_seconds=args.older_than)
        elif args.action == "delete":
            assert args.key is not None
            if not asyncio.run(cache.delete(args.key)):
                print(f"no cache entry named {args.key!r} in {path}", file=sys.stderr)
                return 1
        if args.action == "list":
            entries = cache.entries()
            if args.json:
                print(json.dumps(entries, indent=2, sort_keys=True))
            elif not entries:
                print(f"(no entries in {path})")
            else:
                for row in entries:
                    expiry = (
                        "immortal"
                        if row["expires_in_seconds"] is None
                        else f"expires in {row['expires_in_seconds']:.0f}s"
                    )
                    print(
                        f"{row['key']}  {row['bytes']}B  ttl={row['ttl']:g}  "
                        f"age={row['age_seconds']:.0f}s  {expiry}"
                    )
            return 0
        stats = cache.stats()
        if args.json:
            print(json.dumps(stats, indent=2, sort_keys=True))
        elif args.action == "clear":
            print(f"cleared {path}")
        elif args.action == "vacuum":
            print(f"vacuumed {path}")
        elif args.action == "delete":
            print(f"deleted {args.key} from {path}")
        else:
            print(
                f"{stats['entries']} entries, {stats['bytes'] / 1024:.1f} KiB "
                f"(max {stats['max_entries']} / {stats['max_bytes'] / (1024 * 1024):.1f} MiB) "
                f"at {path}"
            )
    finally:
        cache.close()
    return 0


#: Upper bound on a ``--tickers-file`` read, so a mistaken large file cannot exhaust memory.
MAX_TICKERS_FILE_BYTES = 1024 * 1024


def _read_tickers_file(path: str) -> list[str]:
    """Read tickers from a file (or stdin for ``-``), one per line.

    Blank lines and ``#`` comments are ignored, and reads are bounded so a
    mistaken large input cannot exhaust memory.
    """
    if path == "-":
        try:
            text = sys.stdin.read(MAX_TICKERS_FILE_BYTES + 1)
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"cannot read tickers from stdin: {exc}") from exc
        if len(text) > MAX_TICKERS_FILE_BYTES:
            raise ValueError(
                f"tickers input from stdin exceeds {MAX_TICKERS_FILE_BYTES} bytes"
            )
    else:
        try:
            with Path(path).open("rb") as handle:
                raw = handle.read(MAX_TICKERS_FILE_BYTES + 1)
        except OSError as exc:
            raise ValueError(f"cannot read tickers file {path!r}: {exc}") from exc
        if len(raw) > MAX_TICKERS_FILE_BYTES:
            raise ValueError(
                f"tickers file {path!r} exceeds {MAX_TICKERS_FILE_BYTES} bytes"
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeError as exc:
            raise ValueError(f"cannot read tickers file {path!r}: {exc}") from exc
    tickers: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            tickers.append(line)
    return tickers


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["cache"]:
        return _run_cache(argv[1:])
    if argv[:1] == ["providers"]:
        return _run_providers(argv[1:])
    args = build_parser().parse_args(argv)
    if args.tickers_file is not None:
        try:
            args.ticker = [*args.ticker, *_read_tickers_file(args.tickers_file)]
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
    if not args.ticker:
        print(
            "give at least one TICKER or a --tickers-file with at least one entry",
            file=sys.stderr,
        )
        return 2
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
