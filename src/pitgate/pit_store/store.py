"""DuckDB/Parquet Point-in-Time (PIT) reader with mandatory `as_of_time` lock."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from pitgate.pit_store.adapters import (
    BAR_COLUMNS,
    normalize_utc_us_series,
    normalize_utc_us_timestamp,
)


class PITStore:
    """Point-in-Time Parquet reader backed by DuckDB.

    Enforces `as_of_time` on every query and guarantees `event_time <= as_of_time`.
    """

    def __init__(self, parquet_path: str | Path) -> None:
        self.parquet_path = Path(parquet_path)

    def query(
        self,
        as_of_time: datetime | pd.Timestamp | str | None = None,
        symbols: Sequence[str] | None = None,
        start_time: datetime | pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Read bars strictly at or before `as_of_time` (UTC microsecond precision).

        Raises:
            ValueError: If `as_of_time` is missing, None, NaT, or invalid.
            FileNotFoundError: If the underlying Parquet file does not exist.
        """
        if as_of_time is None:
            raise ValueError("as_of_time is mandatory for Point-in-Time queries and cannot be None.")

        as_of_ts = normalize_utc_us_timestamp(as_of_time)

        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {self.parquet_path}")

        clauses = ["CAST(event_time AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)"]
        params: list[Any] = [str(self.parquet_path), as_of_ts.to_pydatetime()]

        if start_time is not None:
            start_ts = normalize_utc_us_timestamp(start_time)
            if start_ts > as_of_ts:
                raise ValueError("start_time cannot be greater than as_of_time.")
            clauses.append("CAST(event_time AS TIMESTAMPTZ) >= CAST(? AS TIMESTAMPTZ)")
            params.append(start_ts.to_pydatetime())

        if symbols is not None:
            cleaned_symbols = [s.strip().upper() for s in symbols if s.strip()]
            if not cleaned_symbols:
                raise ValueError("symbols filter cannot be empty when provided.")
            placeholders = ", ".join(["?"] * len(cleaned_symbols))
            clauses.append(f"UPPER(symbol) IN ({placeholders})")
            params.extend(cleaned_symbols)

        sql = f"""
            SELECT
                UPPER(CAST(symbol AS VARCHAR)) AS symbol,
                CAST(event_time AS TIMESTAMPTZ) AS event_time,
                CAST(open AS DOUBLE) AS open,
                CAST(high AS DOUBLE) AS high,
                CAST(low AS DOUBLE) AS low,
                CAST(close AS DOUBLE) AS close,
                CAST(volume AS DOUBLE) AS volume,
                CAST(funding_rate AS DOUBLE) AS funding_rate,
                CAST(source AS VARCHAR) AS source
            FROM read_parquet(?)
            WHERE {' AND '.join(clauses)}
            ORDER BY symbol ASC, event_time ASC
        """

        con = duckdb.connect(database=":memory:")
        try:
            con.execute("SET TimeZone = 'UTC'")
            df = con.execute(sql, params).df()
        finally:
            con.close()

        if df.empty:
            return pd.DataFrame(
                {
                    "symbol": pd.Series(dtype="object"),
                    "event_time": pd.Series(dtype="datetime64[us, UTC]"),
                    "open": pd.Series(dtype="float64"),
                    "high": pd.Series(dtype="float64"),
                    "low": pd.Series(dtype="float64"),
                    "close": pd.Series(dtype="float64"),
                    "volume": pd.Series(dtype="float64"),
                    "funding_rate": pd.Series(dtype="float64"),
                    "source": pd.Series(dtype="object"),
                }
            )

        df = df[BAR_COLUMNS].copy()
        df["event_time"] = normalize_utc_us_series(df["event_time"])

        # Defensive PIT invariant check
        if (df["event_time"] > as_of_ts).any():
            raise RuntimeError("PIT invariant violated: returned row with event_time > as_of_time.")

        return df.reset_index(drop=True)
