"""Schema invariants: serialisation, provenance, DataFrame views, config."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from tickerkit.capabilities import Capability
from tickerkit.config import Config
from tickerkit.models import (
    SCHEMA_VERSION,
    Candle,
    DataQuality,
    Discrepancy,
    Identity,
    Market,
    MissingField,
    OHLCVSeries,
    OnchainData,
    OrderBook,
    Provenance,
    TickerSnapshot,
    VenueTicker,
    finite,
    jsonify,
    to_iso,
    utcnow,
)


def rich_snapshot() -> TickerSnapshot:
    now = utcnow()
    prov = Provenance(
        source="coingecko:/coins/markets",
        capability=Capability.AGG_MARKET,
        fetched_at=now,
        exchange_timestamp=now,
        url="https://api.coingecko.com/api/v3/coins/markets",
    )
    return TickerSnapshot(
        identity=Identity(symbol="BTC", name="Bitcoin", coingecko_id="bitcoin"),
        market=Market(
            quote_currency="USD",
            consensus_price=100.0,
            aggregated_price=100.5,
            market_cap=1234.0,
            provenance={"aggregated": prov},
        ),
        venues=(
            VenueTicker(
                exchange="kraken", symbol="BTC/USD", quote_currency="USD",
                bid=99.9, ask=100.1, last=100.0, timestamp=now, provenance=prov,
            ),
        ),
        orderbooks=(
            OrderBook(
                exchange="kraken", symbol="BTC/USD", quote_currency="USD",
                best_bid=99.9, best_ask=100.1, mid=100.0, spread=0.2,
                bid_depth_base=3.0, ask_depth_base=1.0, imbalance=0.5, timestamp=now,
            ),
        ),
        ohlcv=(
            OHLCVSeries(
                exchange="kraken", symbol="BTC/USD", timeframe="1h", quote_currency="USD",
                candles=(
                    Candle(timestamp=now, open=1.0, high=2.0, low=0.5, close=1.5, volume=10.0),
                ),
                provenance=prov,
            ),
        ),
        data_quality=DataQuality(provenance={"market:aggregated": prov}),
        query="BTC",
    )


class TestSerialisation:
    def test_to_dict_is_json_serialisable(self) -> None:
        payload = rich_snapshot().to_dict()
        assert json.loads(json.dumps(payload)) == payload

    def test_to_json_round_trips(self) -> None:
        snap = rich_snapshot()
        assert json.loads(snap.to_json()) == snap.to_dict()

    def test_to_json_compact_form(self) -> None:
        out = rich_snapshot().to_json(indent=None)
        assert "\n" not in out

    def test_timestamps_are_iso_and_utc(self) -> None:
        payload = rich_snapshot().to_dict()
        fetched = payload["data_quality"]["provenance"]["market:aggregated"]["fetched_at"]
        assert fetched.endswith("+00:00")
        assert datetime.fromisoformat(fetched).tzinfo == UTC

    def test_nested_dataclasses_are_expanded(self) -> None:
        payload = rich_snapshot().to_dict()
        assert payload["identity"]["coingecko_id"] == "bitcoin"
        assert payload["venues"][0]["mid"] == pytest.approx(100.0)


class TestMalformedInput:
    def test_from_dict_rejects_a_non_object_payload(self) -> None:
        with pytest.raises(TypeError, match="expected an object"):
            TickerSnapshot.from_dict(["not", "an", "object"])  # type: ignore[arg-type]

    def test_primitive_and_sequence_types_are_checked(self) -> None:
        from tickerkit.models import from_jsonified

        with pytest.raises(TypeError, match="expected str"):
            from_jsonified(123, str)
        with pytest.raises(TypeError, match="expected a sequence"):
            from_jsonified("ABC", tuple[str, ...])
        with pytest.raises(TypeError, match="expected an object"):
            from_jsonified([], dict[str, str])

    def test_unknown_enum_value_is_rejected(self) -> None:
        from tickerkit.models import from_jsonified

        with pytest.raises(ValueError, match="invalid Capability"):
            from_jsonified("not-a-capability", Capability)

    def test_non_finite_float_is_rejected(self) -> None:
        from tickerkit.models import from_jsonified

        with pytest.raises(ValueError, match="finite"):
            from_jsonified(float("nan"), float)

    def test_datetimes_are_normalised_to_utc(self) -> None:
        from tickerkit.models import from_jsonified

        assert from_jsonified("2024-01-01T00:00:00", datetime) == datetime(
            2024, 1, 1, tzinfo=UTC
        )
        assert from_jsonified("2024-01-01T02:00:00+02:00", datetime) == datetime(
            2024, 1, 1, tzinfo=UTC
        )


class TestJsonify:
    def test_non_finite_floats_become_null_not_invalid_json(self) -> None:
        assert json.dumps({"x": float("nan")}) != '{"x": null}'
        assert jsonify(float("nan")) is None
        assert jsonify(float("inf")) is None

    def test_handles_nested_structures(self) -> None:
        assert jsonify({"a": (1, 2), "b": [3.0]}) == {"a": [1, 2], "b": [3.0]}


class TestFinite:
    @pytest.mark.parametrize("value", [None, float("nan"), float("inf"), True, "abc", object()])
    def test_rejects_unusable(self, value: object) -> None:
        assert finite(value) is None

    def test_rejects_integer_too_large_for_float(self) -> None:
        assert finite(10**10000) is None

    def test_accepts_numbers_and_numeric_strings(self) -> None:
        assert finite(1.5) == 1.5
        assert finite("1.5") == 1.5
        assert finite(0) == 0.0


def test_to_iso_handles_none() -> None:
    assert to_iso(None) is None
    assert to_iso(datetime(2024, 1, 1, tzinfo=UTC)).startswith("2024-01-01")


class TestDataFrames:
    def test_frames_have_expected_names_and_columns(self) -> None:
        frames = rich_snapshot().to_dataframes()
        assert {"venues", "orderbook", "ohlcv"} <= set(frames)
        columns = set(frames["venues"].columns)
        assert {"source", "fetched_at", "cached"} <= columns
        # The analysis surface must expose every audit flag, not just staleness.
        assert {
            "is_excluded",
            "deviation_bps",
            "volume_24h_base",
            "timestamp_missing",
        } <= columns
        assert frames["ohlcv"].index.name == "timestamp"

    def test_ohlcv_index_is_utc(self) -> None:
        frame = rich_snapshot().to_dataframes()["ohlcv"]
        assert str(frame.index.tz) == "UTC"

    def test_empty_snapshot_yields_no_frames_rather_than_empty_ones(self) -> None:
        snap = TickerSnapshot(
            identity=Identity(symbol="X"),
            market=Market(quote_currency="USD"),
            data_quality=DataQuality(),
        )
        assert snap.to_dataframes() == {}

    def test_every_venue_row_is_traceable(self) -> None:
        """The stated invariant: every number in the output is traceable to a source."""
        frame = rich_snapshot().to_dataframes()["venues"]
        assert frame["source"].notna().all()
        assert frame["fetched_at"].notna().all()

    def test_records_and_frames_share_one_projection(self) -> None:
        snap = rich_snapshot()
        records = snap.to_records()
        frames = snap.to_dataframes()
        assert list(frames["venues"].columns) == list(records["venues"][0])
        assert records["venues"][0]["cached"] is False
        assert [row["source"] for row in records["ohlcv"]] == ["coingecko:/coins/markets"]
        assert frames["orderbook"].to_dict("records") == records["orderbooks"]


class TestConfig:
    def test_defaults(self) -> None:
        config = Config()
        assert config.quote_currency == "USD"
        assert "binance" in config.exchanges
        assert config.is_fiat_equivalent("USDT")
        assert not config.is_fiat_equivalent("EUR")
        # The deprecated alias must follow the real policy, not the old set membership.
        assert not Config(quote_currency="EUR").is_fiat_equivalent("USDT")

    def test_quote_equivalence_only_permits_stablecoins_for_usd(self) -> None:
        usd = Config()
        assert usd.is_quote_equivalent("USD")
        assert usd.is_quote_equivalent("USDT")
        assert usd.is_quote_equivalent("usdc")
        assert not usd.is_quote_equivalent("EUR")
        assert not usd.is_quote_equivalent("BTC")

        # A stablecoin is not an FX proxy for EUR: that would apply the wrong rate.
        eur = Config(quote_currency="EUR")
        assert eur.is_quote_equivalent("EUR")
        assert not eur.is_quote_equivalent("USDT")
        assert not eur.is_quote_equivalent("USD")

    def test_aggregator_and_stale_knobs_have_conservative_defaults(self) -> None:
        config = Config()
        assert config.aggregator_check_pct == 1.0
        assert config.exclude_stale_from_consensus is True

    def test_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TICKERKIT_QUOTE_CURRENCY", "eur")
        monkeypatch.setenv("TICKERKIT_EXCHANGES", "kraken, bybit")
        monkeypatch.setenv("TICKERKIT_CACHE_TTL", "90")
        monkeypatch.setenv("TICKERKIT_MAX_RETRIES", "not-a-number")

        config = Config.from_env()
        assert config.quote_currency == "EUR"
        assert config.exchanges == ("kraken", "bybit")
        assert config.cache_ttl == 90.0
        assert config.max_retries == 3  # unparseable falls back to the default

    def test_with_overrides_ignores_none(self) -> None:
        base = Config()
        assert base.with_overrides(quote_currency=None) is base
        assert base.with_overrides(quote_currency="EUR").quote_currency == "EUR"

    def test_outlier_threshold(self) -> None:
        assert float(Config(outlier_pct=5.0).outlier_threshold()) == 0.05

    def test_never_hardcodes_a_secret(self) -> None:
        """Config must not carry credentials unless they came from the environment."""
        assert Config().coingecko_api_key is None
        assert Config().coingecko_pro_api_key is None
        assert Config().cmc_api_key is None

    def test_credentials_are_hidden_from_repr(self) -> None:
        config = Config(
            coingecko_api_key="cg-secret",
            coingecko_pro_api_key="pro-secret",
            cmc_api_key="cmc-secret",
        )
        rendered = repr(config)
        assert "cg-secret" not in rendered
        assert "pro-secret" not in rendered
        assert "cmc-secret" not in rendered

    def test_invalid_numeric_env_values_fall_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TICKERKIT_RATE_LIMIT", "-5")
        monkeypatch.setenv("TICKERKIT_HTTP_TIMEOUT", "nan")
        monkeypatch.setenv("TICKERKIT_CACHE_TTL", "inf")
        config = Config.from_env()
        assert config.rate_limit_rpm == 60
        assert config.http_timeout == 15.0
        assert config.cache_ttl == 30.0


class TestDataQualityStatus:
    def test_clean_result_is_ok(self) -> None:
        dq = DataQuality()
        assert dq.ok is True
        assert dq.usable is True
        assert dq.status == "ok"

    def test_missing_price_is_failed_even_without_errors(self) -> None:
        dq = DataQuality(missing=(MissingField(field="market.price", reason="none"),))
        assert dq.ok is True  # narrow historical meaning
        assert dq.usable is False
        assert dq.status == "failed"

    def test_exclusion_and_discrepancy_degrade_but_do_not_fail(self) -> None:
        dq = DataQuality(
            excluded_outliers=("coinbase",),
            discrepancies=(
                Discrepancy(kind="outlier_excluded", detail="d", left_source="coinbase"),
            ),
        )
        assert dq.usable is True
        assert dq.degraded is True
        assert dq.status == "degraded"

    def test_non_critical_missing_does_not_degrade(self) -> None:
        """A metric one aggregator does not publish is normal, not a quality failure."""
        dq = DataQuality(
            missing=(MissingField(field="market.fdv", reason="source does not publish"),)
        )
        assert dq.status == "ok"

    def test_incomplete_history_coverage_degrades_but_stays_usable(self) -> None:
        """A partially covered window still carries history, so it degrades, not fails."""
        dq = DataQuality(
            missing=(
                MissingField(field="history.coverage", reason="window only 30% covered"),
            )
        )
        assert dq.usable is True
        assert dq.status == "degraded"

    def test_provider_scoped_history_gap_is_not_critical_alone(self) -> None:
        """One provider that cannot serve a window is recorded but is not a failure."""
        dq = DataQuality(
            missing=(MissingField(field="history.1d", reason="older than the API allows"),)
        )
        assert dq.usable is True
        assert dq.status == "ok"

    def test_old_provider_error_payload_loads_with_default_kind(self) -> None:
        """A pre-``kind`` payload must still deserialise, not crash."""
        from tickerkit.models import ProviderError as ModelProviderError
        from tickerkit.models import from_jsonified

        payload = {
            "provider": "ccxt",
            "capability": "venue_ticker",
            "exception_type": "ExchangeError",
            "message": "boom",
        }
        err = from_jsonified(payload, ModelProviderError)
        assert isinstance(err, ModelProviderError)
        assert err.kind == "error"
        assert err.capabilities == ()

    def test_unresolved_identity_degrades_a_priced_result(self) -> None:
        dq = DataQuality(
            missing=(
                MissingField(field="identity.coingecko_id", reason="unidentified"),
            )
        )
        assert dq.usable is True
        assert dq.status == "degraded"

    def test_status_is_serialised(self) -> None:
        payload = jsonify(DataQuality())
        assert payload["ok"] is True
        assert payload["usable"] is True
        assert payload["status"] == "ok"


class TestSummary:
    def test_summary_tolerates_an_onchain_record_without_tvl(self) -> None:
        """A matched protocol with no TVL must not crash the default CLI digest."""
        snap = TickerSnapshot(
            identity=Identity(symbol="ABC"),
            market=Market(quote_currency="USD", consensus_price=1.0),
            data_quality=DataQuality(),
            onchain=OnchainData(defillama_slug="abc", tvl=None),
        )

        out = snap.summary()

        assert "ABC" in out
        assert "tvl" not in out


class TestSchemaIsFrozen:
    def test_snapshots_are_immutable(self) -> None:
        snap = rich_snapshot()
        with pytest.raises(AttributeError):
            snap.query = "ETH"  # type: ignore[misc]

    def test_slots_reject_unknown_fields(self) -> None:
        with pytest.raises(TypeError):
            Identity(symbol="BTC", nonsense=True)  # type: ignore[call-arg]


class TestSchemaVersion:
    def test_current_payload_states_the_version(self) -> None:
        assert rich_snapshot().to_dict()["schema_version"] == SCHEMA_VERSION

    def test_old_payload_without_new_fields_still_loads(self) -> None:
        """A 1.0 payload must load and derive the new properties, not crash."""
        payload = rich_snapshot().to_dict()
        payload["schema_version"] = "1.0"
        payload["market"].pop("consensus_spread_pct", None)
        payload["market"].pop("consensus_low_confidence", None)
        for venue in payload["venues"]:
            venue.pop("is_excluded", None)
            venue.pop("mid", None)  # derived, never a field
        payload["data_quality"].pop("usable", None)
        payload["data_quality"].pop("status", None)

        snap = TickerSnapshot.from_dict(payload)

        assert snap.schema_version == "1.0"
        assert snap.venues[0].is_excluded is False
        assert snap.market.consensus_low_confidence is False
        assert snap.data_quality.status == "ok"