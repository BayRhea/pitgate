"""Generate deterministic 5-symbol 1h perp sample dataset (no external API keys required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SYMBOLS: dict[str, dict[str, float]] = {
    "BTC": {"start_price": 92_000.0, "vol": 0.0065, "base_vol": 1_800.0},
    "ETH": {"start_price": 3_300.0, "vol": 0.0085, "base_vol": 14_000.0},
    "SOL": {"start_price": 190.0, "vol": 0.0120, "base_vol": 95_000.0},
    "ARB": {"start_price": 0.85, "vol": 0.0140, "base_vol": 4_200_000.0},
    "AVAX": {"start_price": 38.0, "vol": 0.0115, "base_vol": 180_000.0},
}

BARS_PER_SYMBOL = 1_500
SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_dataset.parquet"


def generate_sample_dataframe(
    bars_per_symbol: int = BARS_PER_SYMBOL,
    seed: int = SEED,
) -> pd.DataFrame:
    """Create deterministic 1h OHLCV + funding bars with UTC microsecond close timestamps."""
    rng = np.random.default_rng(seed)

    # Candle close timestamps (1h bars starting at 2025-01-01T01:00:00Z)
    close_times = pd.date_range(
        start="2025-01-01T01:00:00Z",
        periods=bars_per_symbol,
        freq="1h",
        tz="UTC",
    ).as_unit("us")

    # Shared market factor for realistic cross-asset correlation
    market_shock = rng.normal(0.0, 0.004, size=bars_per_symbol)

    frames: list[pd.DataFrame] = []
    for symbol, cfg in SYMBOLS.items():
        idio_shock = rng.normal(0.0, cfg["vol"], size=bars_per_symbol)
        # Mild volatility clustering via causal rolling std proxy
        returns = 0.55 * market_shock + idio_shock

        closes = np.empty(bars_per_symbol, dtype=np.float64)
        opens = np.empty(bars_per_symbol, dtype=np.float64)
        price = cfg["start_price"]
        for i in range(bars_per_symbol):
            opens[i] = price
            price = max(price * float(np.exp(returns[i])), 1e-4)
            closes[i] = price

        wick_up = np.abs(rng.normal(0.0, cfg["vol"] * 0.65, size=bars_per_symbol))
        wick_dn = np.abs(rng.normal(0.0, cfg["vol"] * 0.65, size=bars_per_symbol))
        highs = np.maximum(opens, closes) * (1.0 + wick_up)
        lows = np.maximum(np.minimum(opens, closes) * (1.0 - wick_dn), 1e-5)

        vol_mult = np.exp(rng.normal(0.0, 0.45, size=bars_per_symbol)) * (1.0 + 15.0 * np.abs(returns))
        volumes = cfg["base_vol"] * vol_mult

        # Causal hourly perp funding rate (~1 bps baseline + trend response)
        funding = 0.0001 + 0.0025 * np.tanh(returns * 20.0) + rng.normal(0.0, 0.00004, size=bars_per_symbol)

        frames.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "event_time": close_times,
                    "open": opens,
                    "high": highs,
                    "low": lows,
                    "close": closes,
                    "volume": volumes,
                    "funding_rate": funding,
                    "source": "sample",
                }
            )
        )

    df = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["symbol", "event_time"], kind="mergesort")
        .reset_index(drop=True)
    )
    df["event_time"] = df["event_time"].dt.as_unit("us")
    return df


def write_sample_parquet(output_path: Path = OUTPUT_PATH) -> Path:
    df = generate_sample_dataframe()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            pa.field("symbol", pa.string()),
            pa.field("event_time", pa.timestamp("us", tz="UTC")),
            pa.field("open", pa.float64()),
            pa.field("high", pa.float64()),
            pa.field("low", pa.float64()),
            pa.field("close", pa.float64()),
            pa.field("volume", pa.float64()),
            pa.field("funding_rate", pa.float64()),
            pa.field("source", pa.string()),
        ]
    )
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, output_path, compression="zstd")
    return output_path


if __name__ == "__main__":
    path = write_sample_parquet()
    size_kb = path.stat().st_size / 1024.0
    print(f"Wrote deterministic sample dataset to {path} ({size_kb:.1f} KiB)")
