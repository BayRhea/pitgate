"""Pluggable Point-in-Time data adapters (zero-key sample + public Hyperliquid perp)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

BAR_COLUMNS: list[str] = [
    "symbol",
    "event_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "funding_rate",
    "source",
]


def normalize_utc_us_timestamp(value: datetime | pd.Timestamp | str | int | float | None) -> pd.Timestamp:
    """Normalize a single timestamp to timezone-aware UTC with microsecond resolution."""
    if value is None:
        raise ValueError("Timestamp must not be None")
    if isinstance(value, str) and not value.strip():
        raise ValueError("Timestamp string must not be empty")

    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"Invalid timestamp value: {value!r}") from exc

    if pd.isna(ts):
        raise ValueError("Timestamp must not be NaT")

    if ts.tzinfo is None:
        ts = ts.tz_localize(timezone.utc)
    else:
        ts = ts.tz_convert(timezone.utc)

    return ts.as_unit("us")


def normalize_utc_us_series(series: pd.Series) -> pd.Series:
    """Normalize a pandas Series of timestamps to datetime64[us, UTC]."""
    dt = pd.to_datetime(series, utc=True)
    if dt.isna().any():
        raise ValueError("event_time series contains NaT values")
    return dt.dt.as_unit("us")


class BaseDataAdapter(ABC):
    """Abstract interface for Point-in-Time OHLCV + funding market data adapters."""

    @abstractmethod
    def fetch_bars(
        self,
        symbols: Sequence[str],
        start_time: datetime | pd.Timestamp | str | None = None,
        end_time: datetime | pd.Timestamp | str | None = None,
        interval: str = "1h",
    ) -> pd.DataFrame:
        """Fetch normalized OHLCV + funding bars with UTC microsecond close timestamps."""

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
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

    @classmethod
    def _normalize_frame(cls, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return cls._empty_frame()

        missing = [col for col in BAR_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required bar columns: {missing}")

        out = df[BAR_COLUMNS].copy()
        out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
        out["event_time"] = normalize_utc_us_series(out["event_time"])
        for col in ("open", "high", "low", "close", "volume", "funding_rate"):
            out[col] = out[col].astype("float64")
        out["source"] = out["source"].astype(str)

        out = (
            out.sort_values(["symbol", "event_time"], kind="mergesort")
            .drop_duplicates(subset=["symbol", "event_time"], keep="last")
            .reset_index(drop=True)
        )
        return out


class ParquetSampleAdapter(BaseDataAdapter):
    """Zero-friction adapter backed by a local Parquet dataset."""

    def __init__(self, parquet_path: str | Path = "data/sample_dataset.parquet") -> None:
        self.parquet_path = Path(parquet_path)

    def fetch_bars(
        self,
        symbols: Sequence[str],
        start_time: datetime | pd.Timestamp | str | None = None,
        end_time: datetime | pd.Timestamp | str | None = None,
        interval: str = "1h",
    ) -> pd.DataFrame:
        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Sample parquet dataset not found: {self.parquet_path}")

        df = pd.read_parquet(self.parquet_path)
        df = self._normalize_frame(df)

        if symbols:
            wanted = {s.strip().upper() for s in symbols if s.strip()}
            df = df[df["symbol"].isin(wanted)]
        if start_time is not None:
            start_ts = normalize_utc_us_timestamp(start_time)
            df = df[df["event_time"] >= start_ts]
        if end_time is not None:
            end_ts = normalize_utc_us_timestamp(end_time)
            df = df[df["event_time"] <= end_ts]

        return df.reset_index(drop=True)


class HyperliquidAdapter(BaseDataAdapter):
    """Public Hyperliquid perp OHLCV + funding adapter (no API key required).

    Uses candle close timestamp `T` (never open timestamp `t`) as `event_time`
    to guarantee zero look-ahead bias, normalized to UTC microseconds.
    """

    INFO_URL = "https://api.hyperliquid.xyz/info"

    def __init__(
        self,
        info_url: str = INFO_URL,
        timeout: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.info_url = info_url
        self.timeout = timeout
        self._external_client = client

    def _post_info(self, client: httpx.Client, payload: dict[str, Any]) -> Any:
        resp = client.post(self.info_url, json=payload)
        resp.raise_for_status()
        return resp.json()

    def _fetch_symbol_bars(
        self,
        client: httpx.Client,
        symbol: str,
        start_ms: int,
        end_ms: int,
        interval: str,
    ) -> pd.DataFrame:
        coin = symbol.strip().upper()
        candles_payload = {
            "type": "candleSnapshot",
            "req": {
                "coin": coin,
                "interval": interval,
                "startTime": start_ms,
                "endTime": end_ms,
            },
        }
        raw_candles = self._post_info(client, candles_payload)
        if not raw_candles:
            return self._empty_frame()

        rows: list[dict[str, Any]] = []
        for candle in raw_candles:
            if "T" not in candle or candle["T"] is None:
                raise ValueError(
                    f"Hyperliquid candle for {coin} missing close timestamp 'T'; "
                    "refusing to fall back to open timestamp 't'."
                )
            close_ts = pd.to_datetime(int(candle["T"]), unit="ms", utc=True).as_unit("us")
            rows.append(
                {
                    "symbol": coin,
                    "event_time": close_ts,
                    "open": float(candle["o"]),
                    "high": float(candle["h"]),
                    "low": float(candle["l"]),
                    "close": float(candle["c"]),
                    "volume": float(candle["v"]),
                    "source": "hyperliquid",
                }
            )

        bars_df = pd.DataFrame(rows).sort_values("event_time", kind="mergesort").reset_index(drop=True)
        bars_df["event_time"] = normalize_utc_us_series(bars_df["event_time"])

        funding_payload = {
            "type": "fundingHistory",
            "coin": coin,
            "startTime": start_ms,
            "endTime": end_ms,
        }
        raw_funding = self._post_info(client, funding_payload)

        if raw_funding:
            funding_rows = [
                {
                    "event_time": pd.to_datetime(int(item["time"]), unit="ms", utc=True).as_unit("us"),
                    "funding_rate": float(item["fundingRate"]),
                }
                for item in raw_funding
                if "time" in item and "fundingRate" in item
            ]
            if funding_rows:
                funding_df = (
                    pd.DataFrame(funding_rows)
                    .sort_values("event_time", kind="mergesort")
                    .drop_duplicates(subset=["event_time"], keep="last")
                )
                funding_df["event_time"] = normalize_utc_us_series(funding_df["event_time"])
                bars_df = pd.merge_asof(
                    bars_df,
                    funding_df,
                    on="event_time",
                    direction="backward",
                )
                bars_df["funding_rate"] = bars_df["funding_rate"].fillna(0.0)
            else:
                bars_df["funding_rate"] = 0.0
        else:
            bars_df["funding_rate"] = 0.0

        return self._normalize_frame(bars_df)

    def fetch_bars(
        self,
        symbols: Sequence[str],
        start_time: datetime | pd.Timestamp | str | None = None,
        end_time: datetime | pd.Timestamp | str | None = None,
        interval: str = "1h",
    ) -> pd.DataFrame:
        if not symbols:
            return self._empty_frame()

        end_ts = (
            normalize_utc_us_timestamp(end_time)
            if end_time is not None
            else pd.Timestamp(datetime.now(timezone.utc)).as_unit("us")
        )
        start_ts = (
            normalize_utc_us_timestamp(start_time)
            if start_time is not None
            else (end_ts - timedelta(days=7)).as_unit("us")
        )
        if start_ts > end_ts:
            raise ValueError("start_time must be <= end_time")

        start_ms = int(start_ts.timestamp() * 1_000)
        end_ms = int(end_ts.timestamp() * 1_000)

        frames: list[pd.DataFrame] = []
        if self._external_client is not None:
            for sym in symbols:
                frame = self._fetch_symbol_bars(self._external_client, sym, start_ms, end_ms, interval)
                if not frame.empty:
                    frames.append(frame)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                for sym in symbols:
                    frame = self._fetch_symbol_bars(client, sym, start_ms, end_ms, interval)
                    if not frame.empty:
                        frames.append(frame)

        if not frames:
            return self._empty_frame()

        combined = pd.concat(frames, ignore_index=True)
        return self._normalize_frame(combined)
