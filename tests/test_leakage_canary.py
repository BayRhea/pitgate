"""Adversarial leakage canary tests for PitGate Point-in-Time (PIT) storage and adapters."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pitgate.pit_store import HyperliquidAdapter, PITStore, ParquetSampleAdapter

SAMPLE_PARQUET = Path(__file__).resolve().parents[1] / "data" / "sample_dataset.parquet"
NUMERIC_COLS = ["open", "high", "low", "close", "volume", "funding_rate"]


def test_sample_dataset_exists_and_has_expected_dimensions() -> None:
    assert SAMPLE_PARQUET.exists(), f"Missing sample dataset at {SAMPLE_PARQUET}"
    df = pd.read_parquet(SAMPLE_PARQUET)

    assert df["symbol"].nunique() == 5
    assert len(df) == 5 * 1_500
    assert str(df["event_time"].dtype) == "datetime64[us, UTC]"
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["volume"] >= 0.0).all()


def test_future_perturbation_1000x_is_bit_equal(tmp_path: Path) -> None:
    """Querying at t_k must remain bit-equal (atol=1e-12) even if all t > t_k bars are corrupted 1000x."""
    raw = pd.read_parquet(SAMPLE_PARQUET)
    unique_times = sorted(raw["event_time"].unique())
    t_k = unique_times[900]

    original_store = PITStore(SAMPLE_PARQUET)
    baseline = original_store.query(as_of_time=t_k)
    assert not baseline.empty
    assert (baseline["event_time"] <= t_k).all()

    # Corrupt EVERY future bar (t > t_k) by 1000x
    corrupted = raw.copy()
    future_mask = corrupted["event_time"] > t_k
    assert future_mask.sum() > 0
    for col in NUMERIC_COLS:
        corrupted.loc[future_mask, col] = corrupted.loc[future_mask, col] * 1000.0 + 999_999.0

    corrupted_path = tmp_path / "corrupted_future_1000x.parquet"
    table = pa.Table.from_pandas(corrupted, preserve_index=False)
    pq.write_table(table, corrupted_path)

    corrupted_store = PITStore(corrupted_path)
    after_corruption = corrupted_store.query(as_of_time=t_k)

    assert len(baseline) == len(after_corruption)
    assert list(baseline.columns) == list(after_corruption.columns)
    assert (baseline["symbol"].to_numpy() == after_corruption["symbol"].to_numpy()).all()
    assert (baseline["event_time"].to_numpy() == after_corruption["event_time"].to_numpy()).all()
    assert (baseline["source"].to_numpy() == after_corruption["source"].to_numpy()).all()

    for col in NUMERIC_COLS:
        np.testing.assert_allclose(
            baseline[col].to_numpy(),
            after_corruption[col].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )
        assert np.array_equal(baseline[col].to_numpy(), after_corruption[col].to_numpy())


@pytest.mark.parametrize("bad_as_of", [None, pd.NaT, "", "   "])
def test_missing_or_invalid_as_of_time_raises_value_error(bad_as_of: object) -> None:
    store = PITStore(SAMPLE_PARQUET)
    with pytest.raises(ValueError):
        store.query(as_of_time=bad_as_of)  # type: ignore[arg-type]


def test_omitted_as_of_time_raises_value_error() -> None:
    store = PITStore(SAMPLE_PARQUET)
    with pytest.raises(ValueError):
        store.query()


def test_event_time_strictly_bounded_and_utc_microseconds() -> None:
    store = PITStore(SAMPLE_PARQUET)
    t_k = pd.Timestamp("2025-01-15T12:00:00Z")
    df = store.query(as_of_time=t_k, symbols=["BTC", "ETH"])

    assert not df.empty
    assert set(df["symbol"].unique()) == {"BTC", "ETH"}
    assert str(df["event_time"].dtype) == "datetime64[us, UTC]"
    assert df["event_time"].max() <= t_k


def test_parquet_sample_adapter_normalizes_utc_microseconds() -> None:
    adapter = ParquetSampleAdapter(SAMPLE_PARQUET)
    df = adapter.fetch_bars(
        symbols=["BTC"],
        start_time="2025-01-01T01:00:00Z",
        end_time="2025-01-01T10:00:00Z",
    )
    assert len(df) == 10
    assert str(df["event_time"].dtype) == "datetime64[us, UTC]"
    assert (df["symbol"] == "BTC").all()


def test_hyperliquid_adapter_uses_close_time_T_not_open_time_t() -> None:
    """HyperliquidAdapter MUST use candle close timestamp `T` (never open `t`) and causal funding."""
    open_ms = 1_735_689_600_000   # 2025-01-01T00:00:00Z
    close_ms = 1_735_693_199_999  # 2025-01-01T00:59:59.999Z
    future_funding_ms = close_ms + 3_600_000

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        if '"candleSnapshot"' in body:
            return httpx.Response(
                200,
                json=[
                    {
                        "t": open_ms,
                        "T": close_ms,
                        "o": "92000.0",
                        "h": "92500.0",
                        "l": "91800.0",
                        "c": "92300.0",
                        "v": "123.45",
                    }
                ],
            )
        if '"fundingHistory"' in body:
            return httpx.Response(
                200,
                json=[
                    {"time": open_ms, "fundingRate": "0.00012"},
                    {"time": future_funding_ms, "fundingRate": "0.99999"},
                ],
            )
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        adapter = HyperliquidAdapter(client=mock_client)
        df = adapter.fetch_bars(
            symbols=["BTC"],
            start_time="2025-01-01T00:00:00Z",
            end_time="2025-01-01T02:00:00Z",
        )
    finally:
        mock_client.close()

    assert len(df) == 1
    assert str(df["event_time"].dtype) == "datetime64[us, UTC]"
    expected_close = pd.to_datetime(close_ms, unit="ms", utc=True).as_unit("us")
    expected_open = pd.to_datetime(open_ms, unit="ms", utc=True).as_unit("us")
    assert df.loc[0, "event_time"] == expected_close
    assert df.loc[0, "event_time"] != expected_open
    # Causal backward join must pick open_ms funding (0.00012), never future funding (0.99999)
    assert np.isclose(df.loc[0, "funding_rate"], 0.00012, atol=1e-12)


def test_hyperliquid_adapter_rejects_candle_without_close_time_T() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[{"t": 1_735_689_600_000, "o": "100", "h": "101", "l": "99", "c": "100", "v": "10"}],
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        adapter = HyperliquidAdapter(client=mock_client)
        with pytest.raises(ValueError, match="missing close timestamp 'T'"):
            adapter.fetch_bars(
                symbols=["BTC"],
                start_time="2025-01-01T00:00:00Z",
                end_time="2025-01-01T02:00:00Z",
            )
    finally:
        mock_client.close()
