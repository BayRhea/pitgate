"""Strictly causal Point-in-Time feature engineering and deterministic 3-state regime classifier.

Rules enforced:
- 24 strictly causal features (float32), zero global scalers, zero future shifts.
- Multi-symbol isolation: every rolling/EWM calculation is isolated per `symbol`
  sorted ascending by `event_time` (UTC microseconds).
- 4 economic clusters: Trend/Momentum, Volatility/Range, Volume/Liquidity, Carry/Funding.
- Deterministic 3-state causal regime classifier (no Gaussian HMM).
- Deterministic `feature_schema_sha256` derived from feature names, order, and cluster map.
"""

from __future__ import annotations

import hashlib
import json
from typing import Final

import numpy as np
import pandas as pd

SCHEMA_VERSION: Final[str] = "0.1"
EPS: Final[float] = 1e-12

ECONOMIC_CLUSTERS: Final[tuple[str, ...]] = (
    "Trend/Momentum",
    "Volatility/Range",
    "Volume/Liquidity",
    "Carry/Funding",
)

REGIME_STATES: Final[tuple[str, ...]] = (
    "low_vol",
    "normal",
    "high_vol",
)

FEATURE_CLUSTERS: Final[dict[str, str]] = {
    # 1. Trend/Momentum (6)
    "ret_1": "Trend/Momentum",
    "ret_4": "Trend/Momentum",
    "ret_12": "Trend/Momentum",
    "ret_24": "Trend/Momentum",
    "ema_spread_8_24": "Trend/Momentum",
    "rsi_14": "Trend/Momentum",
    # 2. Volatility/Range (6)
    "rvol_12": "Volatility/Range",
    "rvol_24": "Volatility/Range",
    "vol_ratio_12_48": "Volatility/Range",
    "atr_pct_14": "Volatility/Range",
    "hl_range_pct": "Volatility/Range",
    "close_pos_in_range": "Volatility/Range",
    # 3. Volume/Liquidity (6)
    "log_vol_1": "Volume/Liquidity",
    "vol_z_24": "Volume/Liquidity",
    "vol_ratio_6_24": "Volume/Liquidity",
    "dollar_vol_log": "Volume/Liquidity",
    "amihud_illiquidity_12": "Volume/Liquidity",
    "signed_vol_imbalance_12": "Volume/Liquidity",
    # 4. Carry/Funding (6)
    "funding_rate": "Carry/Funding",
    "funding_ma_8": "Carry/Funding",
    "funding_ma_24": "Carry/Funding",
    "funding_delta_8": "Carry/Funding",
    "funding_z_24": "Carry/Funding",
    "funding_cum_24": "Carry/Funding",
}

FEATURE_NAMES: Final[tuple[str, ...]] = tuple(FEATURE_CLUSTERS.keys())

REQUIRED_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "symbol",
    "event_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "funding_rate",
)


def get_feature_schema() -> dict[str, object]:
    """Return the canonical JSON-serializable feature schema definition."""
    return {
        "schema_version": SCHEMA_VERSION,
        "dtype": "float32",
        "feature_names": list(FEATURE_NAMES),
        "feature_clusters": {name: FEATURE_CLUSTERS[name] for name in FEATURE_NAMES},
        "regime_states": list(REGIME_STATES),
    }


def get_feature_schema_sha256() -> str:
    """Compute the deterministic SHA-256 digest of feature names, order, and cluster map."""
    canonical = json.dumps(
        get_feature_schema(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


FEATURE_SCHEMA_SHA256: Final[str] = get_feature_schema_sha256()


def _normalize_event_time_series(series: pd.Series) -> pd.Series:
    """Normalize timestamps to timezone-aware UTC with microsecond resolution."""
    ts = pd.to_datetime(series, utc=True)
    return ts.dt.as_unit("us")


def _compute_symbol_features(sym_df: pd.DataFrame) -> pd.DataFrame:
    """Compute all 24 causal float32 features and 3-state regime for a single symbol.

    `sym_df` must already be sorted ascending by `event_time`.
    """
    close = sym_df["close"].astype(np.float64)
    high = sym_df["high"].astype(np.float64)
    low = sym_df["low"].astype(np.float64)
    volume = sym_df["volume"].astype(np.float64).clip(lower=0.0)
    funding = sym_df["funding_rate"].astype(np.float64)

    log_close = np.log(close.clip(lower=EPS))

    # --- 1. Trend/Momentum ---
    ret_1 = log_close.diff(1)
    ret_4 = log_close.diff(4)
    ret_12 = log_close.diff(12)
    ret_24 = log_close.diff(24)

    ema_8 = close.ewm(span=8, adjust=False, min_periods=1).mean()
    ema_24 = close.ewm(span=24, adjust=False, min_periods=1).mean()
    ema_spread_8_24 = (ema_8 - ema_24) / (ema_24 + EPS)

    delta_close = close.diff(1)
    gain = delta_close.clip(lower=0.0)
    loss = (-delta_close).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean()
    rsi_14 = avg_gain / (avg_gain + avg_loss + EPS)

    # --- 2. Volatility/Range ---
    rvol_12 = ret_1.rolling(window=12, min_periods=2).std(ddof=1)
    rvol_24 = ret_1.rolling(window=24, min_periods=2).std(ddof=1)
    rvol_48 = ret_1.rolling(window=48, min_periods=4).std(ddof=1)
    vol_ratio_12_48 = rvol_12 / (rvol_48 + EPS)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean()
    atr_pct_14 = atr_14 / (close + EPS)
    hl_range_pct = (high - low) / (close + EPS)
    close_pos_in_range = (close - low) / (high - low + EPS)

    # --- 3. Volume/Liquidity ---
    log_vol_1 = np.log1p(volume)
    vol_mean_24 = log_vol_1.rolling(window=24, min_periods=2).mean()
    vol_std_24 = log_vol_1.rolling(window=24, min_periods=2).std(ddof=1)
    vol_z_24 = (log_vol_1 - vol_mean_24) / (vol_std_24 + EPS)

    vol_ma_6 = volume.rolling(window=6, min_periods=1).mean()
    vol_ma_24 = volume.rolling(window=24, min_periods=1).mean()
    vol_ratio_6_24 = vol_ma_6 / (vol_ma_24 + EPS)

    dollar_vol_log = np.log1p((close * volume).clip(lower=0.0))
    amihud_raw = ret_1.abs() / (dollar_vol_log + EPS)
    amihud_illiquidity_12 = amihud_raw.rolling(window=12, min_periods=1).mean()

    signed_vol = np.sign(ret_1.fillna(0.0)) * volume
    vol_ma_12 = volume.rolling(window=12, min_periods=1).mean()
    signed_vol_imbalance_12 = (
        signed_vol.rolling(window=12, min_periods=1).mean() / (vol_ma_12 + EPS)
    )

    # --- 4. Carry/Funding ---
    funding_ma_8 = funding.rolling(window=8, min_periods=1).mean()
    funding_ma_24 = funding.rolling(window=24, min_periods=1).mean()
    funding_std_24 = funding.rolling(window=24, min_periods=2).std(ddof=1)
    funding_delta_8 = funding - funding_ma_8
    funding_z_24 = (funding - funding_ma_24) / (funding_std_24 + EPS)
    funding_cum_24 = funding.rolling(window=24, min_periods=1).sum()

    # --- Deterministic 3-state causal regime classifier (no HMM) ---
    q33 = rvol_24.rolling(window=96, min_periods=12).quantile(0.33)
    q67 = rvol_24.rolling(window=96, min_periods=12).quantile(0.67)
    regime = np.full(len(sym_df), "normal", dtype=object)
    valid_q = rvol_24.notna() & q33.notna() & q67.notna()
    regime = np.where(valid_q & (rvol_24 <= q33), "low_vol", regime)
    regime = np.where(valid_q & (rvol_24 >= q67), "high_vol", regime)

    feature_data: dict[str, pd.Series] = {
        "ret_1": ret_1,
        "ret_4": ret_4,
        "ret_12": ret_12,
        "ret_24": ret_24,
        "ema_spread_8_24": ema_spread_8_24,
        "rsi_14": rsi_14,
        "rvol_12": rvol_12,
        "rvol_24": rvol_24,
        "vol_ratio_12_48": vol_ratio_12_48,
        "atr_pct_14": atr_pct_14,
        "hl_range_pct": hl_range_pct,
        "close_pos_in_range": close_pos_in_range,
        "log_vol_1": log_vol_1,
        "vol_z_24": vol_z_24,
        "vol_ratio_6_24": vol_ratio_6_24,
        "dollar_vol_log": dollar_vol_log,
        "amihud_illiquidity_12": amihud_illiquidity_12,
        "signed_vol_imbalance_12": signed_vol_imbalance_12,
        "funding_rate": funding,
        "funding_ma_8": funding_ma_8,
        "funding_ma_24": funding_ma_24,
        "funding_delta_8": funding_delta_8,
        "funding_z_24": funding_z_24,
        "funding_cum_24": funding_cum_24,
    }

    out = pd.DataFrame(index=sym_df.index)
    out["symbol"] = sym_df["symbol"].values
    out["event_time"] = sym_df["event_time"].values
    out["regime"] = regime
    for name in FEATURE_NAMES:
        arr = feature_data[name].to_numpy(dtype=np.float64, copy=False)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        out[name] = arr.astype(np.float32)

    return out


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 24 strictly causal float32 features and 3-state causal regime.

    All rolling and exponential calculations are isolated strictly per `symbol`
    in ascending `event_time` order. Returned rows preserve the input index alignment.
    """
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for compute_features: {missing}")

    if df.empty:
        empty_cols: dict[str, pd.Series] = {
            "symbol": pd.Series(dtype="object"),
            "event_time": pd.Series(dtype="datetime64[us, UTC]"),
            "regime": pd.Series(dtype="object"),
        }
        for name in FEATURE_NAMES:
            empty_cols[name] = pd.Series(dtype=np.float32)
        return pd.DataFrame(empty_cols, index=df.index)

    work = df.loc[:, list(REQUIRED_INPUT_COLUMNS)].copy()
    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()
    work["event_time"] = _normalize_event_time_series(work["event_time"])

    parts: list[pd.DataFrame] = []
    for _, grp in work.groupby("symbol", sort=False):
        grp_sorted = grp.sort_values("event_time", kind="mergesort")
        parts.append(_compute_symbol_features(grp_sorted))

    combined = pd.concat(parts, axis=0)
    combined = combined.reindex(df.index)
    combined["event_time"] = _normalize_event_time_series(combined["event_time"])
    for name in FEATURE_NAMES:
        combined[name] = combined[name].astype(np.float32)

    return combined
