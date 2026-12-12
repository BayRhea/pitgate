"""Triple-Barrier labeling (pessimistic intra-bar SL, 15 bps cost, Average Uniqueness)
and deterministic Red-Team / planted-edge synthetic dataset generators.

Rules enforced:
- Multi-symbol isolation: all rolling volatility, barrier scans, and uniqueness
  computations run strictly per `symbol` in ascending `event_time` order.
- CPCV contract: output includes `exit_time` (t1, UTC microseconds), `net_return`
  (after 15 bps round-trip cost), binary `label`, and `sample_weight` (Average Uniqueness).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final

import numpy as np
import pandas as pd

DEFAULT_COST_BPS: Final[float] = 15.0
EPS: Final[float] = 1e-12
REQUIRED_LABEL_COLUMNS: Final[tuple[str, ...]] = (
    "symbol",
    "event_time",
    "open",
    "high",
    "low",
    "close",
)


def _normalize_event_time_series(series: pd.Series) -> pd.Series:
    """Normalize timestamps to timezone-aware UTC with microsecond resolution."""
    ts = pd.to_datetime(series, utc=True)
    return ts.dt.as_unit("us")


def _compute_average_uniqueness(exit_indices: np.ndarray) -> np.ndarray:
    """Compute per-sample Average Uniqueness over active return intervals (i, exit_i].

    A label entered at close[i] and exited at exit_i depends on returns at bars
    `i + 1 .. exit_i`. Computing concurrency on that exact return span runs in O(n).
    """
    n = len(exit_indices)
    if n == 0:
        return np.empty(0, dtype=np.float32)

    diff = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        j = int(exit_indices[i])
        if j > i:
            diff[i + 1] += 1
            diff[j + 1] -= 1

    concurrency = np.cumsum(diff[:n])
    inv_c = np.zeros(n, dtype=np.float64)
    active = concurrency > 0
    inv_c[active] = 1.0 / concurrency[active]

    prefix_inv = np.zeros(n + 1, dtype=np.float64)
    prefix_inv[1:] = np.cumsum(inv_c)

    uniqueness = np.ones(n, dtype=np.float64)
    for i in range(n):
        j = int(exit_indices[i])
        span = j - i
        if span > 0:
            uniqueness[i] = (prefix_inv[j + 1] - prefix_inv[i + 1]) / float(span)
        else:
            uniqueness[i] = 1.0

    return np.clip(uniqueness, 0.0, 1.0).astype(np.float32)


def _label_single_symbol(
    sym_df: pd.DataFrame,
    pt_mult: float,
    sl_mult: float,
    max_holding_bars: int,
    cost_bps: float,
    vol_window: int,
    min_vol: float,
    min_net_return: float,
) -> pd.DataFrame:
    """Run Triple-Barrier labeling on a single symbol sorted ascending by `event_time`."""
    n = len(sym_df)
    close = sym_df["close"].to_numpy(dtype=np.float64)
    high = sym_df["high"].to_numpy(dtype=np.float64)
    low = sym_df["low"].to_numpy(dtype=np.float64)
    event_times = sym_df["event_time"].to_numpy()

    # Strictly causal rolling volatility for barrier width
    log_close = np.log(np.maximum(close, EPS))
    ret_1 = pd.Series(log_close).diff(1)
    causal_vol = (
        ret_1.rolling(window=vol_window, min_periods=2)
        .std(ddof=1)
        .fillna(min_vol)
        .clip(lower=min_vol)
        .to_numpy(dtype=np.float64)
    )

    cost = cost_bps / 10_000.0
    exit_indices = np.empty(n, dtype=np.int64)
    gross_returns = np.zeros(n, dtype=np.float64)
    net_returns = np.zeros(n, dtype=np.float64)
    labels = np.zeros(n, dtype=np.int8)
    barrier_hits = np.zeros(n, dtype=np.int8)
    holding_bars = np.zeros(n, dtype=np.int32)
    has_forward_bar = np.zeros(n, dtype=bool)

    for i in range(n):
        if i >= n - 1:
            exit_indices[i] = i
            gross_returns[i] = 0.0
            net_returns[i] = -cost
            labels[i] = 0
            barrier_hits[i] = 0
            holding_bars[i] = 0
            has_forward_bar[i] = False
            continue

        has_forward_bar[i] = True
        entry_price = close[i]
        sigma = causal_vol[i]
        tp_price = entry_price * (1.0 + pt_mult * sigma)
        sl_price = entry_price * (1.0 - sl_mult * sigma)

        j_limit = min(i + max_holding_bars, n - 1)
        hit_idx = j_limit
        hit_type = 0
        g_ret = (close[j_limit] / entry_price) - 1.0

        for j in range(i + 1, j_limit + 1):
            # Pessimistic intra-bar SL priority: evaluate SL before TP on the same bar
            if low[j] <= sl_price:
                hit_idx = j
                hit_type = -1
                g_ret = (sl_price / entry_price) - 1.0
                break
            if high[j] >= tp_price:
                hit_idx = j
                hit_type = 1
                g_ret = (tp_price / entry_price) - 1.0
                break

        n_ret = g_ret - cost
        exit_indices[i] = hit_idx
        gross_returns[i] = g_ret
        net_returns[i] = n_ret
        labels[i] = 1 if n_ret > min_net_return else 0
        barrier_hits[i] = hit_type
        holding_bars[i] = hit_idx - i

    sample_weight = _compute_average_uniqueness(exit_indices)

    out = pd.DataFrame(index=sym_df.index)
    out["symbol"] = sym_df["symbol"].values
    out["event_time"] = sym_df["event_time"].values
    out["exit_time"] = event_times[exit_indices]
    out["label"] = labels
    out["net_return"] = net_returns.astype(np.float32)
    out["gross_return"] = gross_returns.astype(np.float32)
    out["barrier_hit"] = barrier_hits
    out["holding_bars"] = holding_bars
    out["sample_weight"] = sample_weight
    out["has_forward_bar"] = has_forward_bar
    return out


def triple_barrier_label(
    df: pd.DataFrame,
    pt_mult: float = 1.5,
    sl_mult: float = 1.0,
    max_holding_bars: int = 3,
    cost_bps: float = DEFAULT_COST_BPS,
    vol_window: int = 24,
    min_vol: float = 0.002,
    min_net_return: float = 0.0,
) -> pd.DataFrame:
    """Apply Triple-Barrier labeling isolated strictly per `symbol` in ascending `event_time`.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame containing `symbol`, `event_time`, `open`, `high`, `low`, `close`.
    pt_mult : float
        Profit-take barrier multiplier of causal rolling volatility.
    sl_mult : float
        Stop-loss barrier multiplier of causal rolling volatility (checked before TP intra-bar).
    max_holding_bars : int
        Vertical barrier horizon in bars (>= 1).
    cost_bps : float
        Round-trip transaction cost in basis points (default 15.0 bps).
    vol_window : int
        Causal rolling volatility window for barrier scaling.
    min_vol : float
        Minimum volatility floor.
    min_net_return : float
        Threshold on `net_return` above which `label == 1`.

    Returns
    -------
    pd.DataFrame
        Aligned with `df.index`, containing `symbol`, `event_time`, `exit_time` (t1, UTC us),
        `label`, `net_return`, `gross_return`, `barrier_hit`, `holding_bars`,
        `sample_weight` (Average Uniqueness), and `has_forward_bar`.
    """
    if max_holding_bars < 1:
        raise ValueError("max_holding_bars must be >= 1")
    if pt_mult <= 0.0 or sl_mult <= 0.0:
        raise ValueError("pt_mult and sl_mult must be > 0")
    if cost_bps < 0.0:
        raise ValueError("cost_bps must be >= 0")

    missing = [col for col in REQUIRED_LABEL_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for triple_barrier_label: {missing}")

    if df.empty:
        return pd.DataFrame(
            {
                "symbol": pd.Series(dtype="object"),
                "event_time": pd.Series(dtype="datetime64[us, UTC]"),
                "exit_time": pd.Series(dtype="datetime64[us, UTC]"),
                "label": pd.Series(dtype=np.int8),
                "net_return": pd.Series(dtype=np.float32),
                "gross_return": pd.Series(dtype=np.float32),
                "barrier_hit": pd.Series(dtype=np.int8),
                "holding_bars": pd.Series(dtype=np.int32),
                "sample_weight": pd.Series(dtype=np.float32),
                "has_forward_bar": pd.Series(dtype=bool),
            },
            index=df.index,
        )

    work = df.loc[:, list(REQUIRED_LABEL_COLUMNS)].copy()
    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()
    work["event_time"] = _normalize_event_time_series(work["event_time"])

    parts: list[pd.DataFrame] = []
    for _, grp in work.groupby("symbol", sort=False):
        grp_sorted = grp.sort_values("event_time", kind="mergesort")
        parts.append(
            _label_single_symbol(
                grp_sorted,
                pt_mult=pt_mult,
                sl_mult=sl_mult,
                max_holding_bars=max_holding_bars,
                cost_bps=cost_bps,
                vol_window=vol_window,
                min_vol=min_vol,
                min_net_return=min_net_return,
            )
        )

    combined = pd.concat(parts, axis=0).reindex(df.index)
    combined["event_time"] = _normalize_event_time_series(combined["event_time"])
    combined["exit_time"] = _normalize_event_time_series(combined["exit_time"])
    return combined


def _build_ohlc_bars(
    symbol: str,
    event_times: pd.DatetimeIndex,
    log_returns: np.ndarray,
    volumes: np.ndarray,
    funding_rates: np.ndarray,
    rng: np.random.Generator,
    base_price: float,
    source: str,
) -> pd.DataFrame:
    """Construct valid OHLCV + funding bar DataFrame matching BarRecord invariants."""
    n = len(log_returns)
    opens = np.empty(n, dtype=np.float64)
    closes = np.empty(n, dtype=np.float64)
    highs = np.empty(n, dtype=np.float64)
    lows = np.empty(n, dtype=np.float64)

    prev_close = base_price
    for i in range(n):
        o = prev_close
        c = max(o * float(np.exp(log_returns[i])), 1e-6)
        wick_scale = max(abs(log_returns[i]) * 0.6, 0.0015)
        up_wick = abs(float(rng.normal(0.0, wick_scale)))
        dn_wick = abs(float(rng.normal(0.0, wick_scale)))
        h = max(o, c) * (1.0 + up_wick)
        lo = max(min(o, c) * (1.0 - dn_wick), 1e-6)
        opens[i] = o
        closes[i] = c
        highs[i] = max(h, o, c)
        lows[i] = min(lo, o, c)
        prev_close = c

    return pd.DataFrame(
        {
            "symbol": symbol,
            "event_time": event_times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.maximum(volumes, 0.0),
            "funding_rate": funding_rates,
            "source": source,
        }
    )


def _make_utc_index(start_utc: datetime, n_bars: int, freq: str) -> pd.DatetimeIndex:
    """Create a UTC microsecond DatetimeIndex."""
    start = pd.Timestamp(start_utc)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    return pd.date_range(start=start, periods=n_bars, freq=freq, tz="UTC").as_unit("us")


def generate_redteam_noise_dataset(
    n_bars_per_symbol: int = 1200,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    seed: int = 42,
    freq: str = "1h",
    start_utc: datetime = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
) -> pd.DataFrame:
    """Generate deterministic pure-noise random-walk OHLCV + funding data (zero edge).

    Overfitting Firewall must REJECT models trained on this dataset.
    """
    rng = np.random.default_rng(seed)
    event_times = _make_utc_index(start_utc, n_bars_per_symbol, freq)
    base_prices = {"BTC": 60000.0, "ETH": 3000.0, "SOL": 150.0}

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        sym_u = sym.strip().upper()
        rets = rng.normal(0.0, 0.008, size=n_bars_per_symbol)
        vols = rng.lognormal(mean=8.0, sigma=0.7, size=n_bars_per_symbol)
        funding = rng.normal(0.0001, 0.0003, size=n_bars_per_symbol)
        frames.append(
            _build_ohlc_bars(
                symbol=sym_u,
                event_times=event_times,
                log_returns=rets,
                volumes=vols,
                funding_rates=funding,
                rng=rng,
                base_price=base_prices.get(sym_u, 100.0),
                source="redteam_noise",
            )
        )

    out = pd.concat(frames, axis=0, ignore_index=True)
    out["event_time"] = _normalize_event_time_series(out["event_time"])
    return out


def generate_redteam_leaky_dataset(
    n_bars_per_symbol: int = 1200,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    seed: int = 1337,
    freq: str = "1h",
    leak_fraction: float = 0.75,
    start_utc: datetime = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
) -> pd.DataFrame:
    """Generate deterministic random-walk data with covert look-ahead leakage in `funding_rate`.

    During the first `leak_fraction` of each symbol's history, `funding_rate[t]` secretly
    encodes the future return `ret[t + 1]` (covert look-ahead leakage), while the final
    holdout segment (`1 - leak_fraction`) reverts to pure noise so locked-holdout evaluation
    and Firewall gates catch and REJECT the leaky model.
    """
    if not (0.1 <= leak_fraction <= 0.95):
        raise ValueError("leak_fraction must be within [0.1, 0.95]")

    rng = np.random.default_rng(seed)
    event_times = _make_utc_index(start_utc, n_bars_per_symbol, freq)
    base_prices = {"BTC": 60000.0, "ETH": 3000.0, "SOL": 150.0}
    leak_cutoff = int(n_bars_per_symbol * leak_fraction)

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        sym_u = sym.strip().upper()
        rets = rng.normal(0.0, 0.008, size=n_bars_per_symbol)
        vols = rng.lognormal(mean=8.0, sigma=0.7, size=n_bars_per_symbol)
        funding = rng.normal(0.0001, 0.0003, size=n_bars_per_symbol)

        # Covert look-ahead leakage: peeks at next bar's return in the pre-holdout region
        future_ret = np.roll(rets, -1)
        future_ret[-1] = 0.0
        funding[:leak_cutoff] = (
            0.20 * future_ret[:leak_cutoff] + rng.normal(0.0, 0.0002, size=leak_cutoff)
        )

        frames.append(
            _build_ohlc_bars(
                symbol=sym_u,
                event_times=event_times,
                log_returns=rets,
                volumes=vols,
                funding_rates=funding,
                rng=rng,
                base_price=base_prices.get(sym_u, 100.0),
                source="redteam_leaky",
            )
        )

    out = pd.concat(frames, axis=0, ignore_index=True)
    out["event_time"] = _normalize_event_time_series(out["event_time"])
    return out


def generate_planted_edge_dataset(
    n_bars_per_symbol: int = 1200,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    seed: int = 2026,
    freq: str = "1h",
    start_utc: datetime = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
) -> pd.DataFrame:
    """Generate deterministic multi-symbol sandbox data with a strictly causal planted edge.

    Bar `t`'s return depends strictly on observable state from `t - 1` and earlier
    (momentum spread, funding carry z-score, and volume surge) plus Gaussian noise.
    Designed to pair with `triple_barrier_label(..., max_holding_bars=2)` or `3`
    for average uniqueness >= 0.45 and end-to-end APPROVED Firewall verification.
    """
    rng = np.random.default_rng(seed)
    event_times = _make_utc_index(start_utc, n_bars_per_symbol, freq)
    base_prices = {"BTC": 60000.0, "ETH": 3000.0, "SOL": 150.0}

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        sym_u = sym.strip().upper()
        base = base_prices.get(sym_u, 100.0)

        # Causal exogenous processes for funding and volume
        funding = np.zeros(n_bars_per_symbol, dtype=np.float64)
        log_vol = np.zeros(n_bars_per_symbol, dtype=np.float64)
        for t in range(n_bars_per_symbol):
            prev_f = funding[t - 1] if t > 0 else 0.0
            funding[t] = 0.80 * prev_f + float(rng.normal(0.0, 0.0004))
            prev_lv = log_vol[t - 1] if t > 0 else 8.0
            log_vol[t] = 8.0 + 0.55 * (prev_lv - 8.0) + float(rng.normal(0.0, 0.65))
        volumes = np.exp(log_vol)

        # Generate returns strictly causally from t-1 state
        rets = np.zeros(n_bars_per_symbol, dtype=np.float64)
        ema_fast = base
        ema_slow = base
        price = base
        alpha_fast = 2.0 / (8.0 + 1.0)
        alpha_slow = 2.0 / (24.0 + 1.0)

        for t in range(n_bars_per_symbol):
            if t == 0:
                rets[t] = float(rng.normal(0.0, 0.0065))
            else:
                # Strictly past state (<= t - 1)
                spread_prev = (ema_fast - ema_slow) / (ema_slow + EPS)
                f_win = funding[max(0, t - 24) : t]
                f_mean = float(np.mean(f_win))
                f_std = float(np.std(f_win, ddof=1)) if len(f_win) > 1 else 0.0004
                f_z_prev = (funding[t - 1] - f_mean) / (f_std + EPS)

                lv_win = log_vol[max(0, t - 24) : t]
                lv_mean = float(np.mean(lv_win))
                lv_std = float(np.std(lv_win, ddof=1)) if len(lv_win) > 1 else 0.65
                lv_z_prev = (log_vol[t - 1] - lv_mean) / (lv_std + EPS)

                causal_score = (
                    0.50 * np.clip(spread_prev / 0.008, -2.5, 2.5)
                    - 0.45 * np.clip(f_z_prev, -2.5, 2.5)
                    + 0.25 * np.clip(lv_z_prev, -2.5, 2.5) * np.sign(rets[t - 1])
                )
                drift = 0.0050 * float(np.tanh(causal_score))
                rets[t] = drift + float(rng.normal(0.0, 0.0065))

            price = max(price * float(np.exp(rets[t])), 1e-6)
            ema_fast = alpha_fast * price + (1.0 - alpha_fast) * ema_fast
            ema_slow = alpha_slow * price + (1.0 - alpha_slow) * ema_slow

        frames.append(
            _build_ohlc_bars(
                symbol=sym_u,
                event_times=event_times,
                log_returns=rets,
                volumes=volumes,
                funding_rates=funding,
                rng=rng,
                base_price=base,
                source="planted_edge",
            )
        )

    out = pd.concat(frames, axis=0, ignore_index=True)
    out["event_time"] = _normalize_event_time_series(out["event_time"])
    return out
