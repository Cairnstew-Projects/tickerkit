"""The `tickerkit providers` readiness listing: offline and truthful about optional keys."""

from __future__ import annotations

import json

import pytest

from tickerkit import cli


def _block_fetching(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail(*_: object, **__: object) -> object:
        raise AssertionError("tickerkit providers must not fetch")

    monkeypatch.setattr(cli, "aget_tickers", fail)
    monkeypatch.setattr(cli, "aget_history", fail)


def test_providers_lists_readiness_without_fetching(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _block_fetching(monkeypatch)
    monkeypatch.delenv("TICKERKIT_CMC_API_KEY", raising=False)

    assert cli.main(["providers"]) == 0
    out = capsys.readouterr().out
    assert "coingecko" in out and "ready" in out
    assert "coinmarketcap" in out and "skipped" in out
    assert "TICKERKIT_CMC_API_KEY" in out


def test_providers_json_reflects_capabilities_and_optional_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _block_fetching(monkeypatch)
    monkeypatch.delenv("TICKERKIT_CMC_API_KEY", raising=False)

    assert cli.main(["providers", "--json"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert list(rows) == ["coingecko", "coinpaprika", "ccxt", "defillama", "coinmarketcap"]
    assert rows["coingecko"]["available"] is True
    assert rows["coingecko"]["rate_limit_rpm"] == 12
    assert "agg_market" in rows["coingecko"]["capabilities"]
    assert rows["ccxt"]["rate_limit_rpm"] is None
    assert "derivatives_history" in rows["ccxt"]
    assert rows["coinmarketcap"]["available"] is False
    assert "TICKERKIT_CMC_API_KEY" in rows["coinmarketcap"]["reason"]

    monkeypatch.setenv("TICKERKIT_CMC_API_KEY", "test-key")
    assert cli.main(["providers", "--json"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["coinmarketcap"]["available"] is True
    assert rows["coinmarketcap"]["reason"] is None

    monkeypatch.setenv("TICKERKIT_COINGECKO_API_KEY", "test-key")
    assert cli.main(["providers", "--json"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["coingecko"]["rate_limit_rpm"] == 100
