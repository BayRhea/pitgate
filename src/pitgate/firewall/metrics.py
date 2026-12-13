"""Overfitting Firewall statistical metrics matching specs/contracts.py FirewallMetrics.

Computes:
- PBO (Probability of Backtest Overfitting)
- DSR (Deflated Sharpe Ratio)
- BSS (Brier Skill Score)
- ECE (Expected Calibration Error)
- Spiegelhalter Z-statistic
- Holdout Sharpe Ratio (annualized, post-cost)
- Holdout ROC-AUC
- Mean CPCV Purge Ratio
- Mean Average Uniqueness
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, rankdata, skew
from sklearn.metrics import roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from specs.contracts import FirewallMetrics

EULER_MASCHERONI: float = 0.5772156649015329
EPS: float = 1e-12


def compute_pbo(is_scores: np.ndarray, oos_scores: np.ndarray) -> float:
    """Compute Probability of Backtest Overfitting (Bailey et al., 2015).

    Parameters
    ----------
    is_scores : np.ndarray
        In-sample performance matrix of shape `(n_splits, n_trials)`.
    oos_scores : np.ndarray
        Out-of-sample performance matrix of shape `(n_splits, n_trials)`.

    Returns
    -------
    float
        PBO in `[0.0, 1.0]`.
    """
    is_mat = np.asarray(is_scores, dtype=np.float64)
    oos_mat = np.asarray(oos_scores, dtype=np.float64)
    if is_mat.ndim != 2 or oos_mat.ndim != 2 or is_mat.shape != oos_mat.shape:
        raise ValueError("is_scores and oos_scores must be 2D arrays of identical shape.")

    n_splits, n_trials = is_mat.shape
    if n_splits == 0 or n_trials == 0:
        return 1.0

    if n_trials == 1:
        return float(np.mean(oos_mat[:, 0] <= 0.0))

    overfit_flags: list[float] = []
    for s in range(n_splits):
        best_is_idx = int(np.argmax(is_mat[s]))
        # If the IS-best strategy has non-positive OOS Sharpe, count as overfit
        if oos_mat[s, best_is_idx] <= 0.0:
            overfit_flags.append(1.0)
            continue
        ranks = rankdata(oos_mat[s], method="average")
        w = float(ranks[best_is_idx]) / float(n_trials + 1)
        w = min(max(w, 1e-6), 1.0 - 1e-6)
        logit = math.log(w / (1.0 - w))
        overfit_flags.append(1.0 if logit <= 0.0 else 0.0)

    return float(np.clip(np.mean(overfit_flags), 0.0, 1.0))


def compute_dsr(
    returns: np.ndarray,
    n_trials: int = 1,
    sr_variance: float | None = None,
) -> float:
    """Compute Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Uses per-bar (non-annualized) Sharpe ratio `sr_hat` and raw Pearson kurtosis
    `kappa` (`fisher=False`, i.e. `3.0` for a normal distribution) so the
    variance denominator `1 - g3 * sr_hat + ((kappa - 1) / 4) * sr_hat**2`
    reduces to `1 + 0.5 * sr_hat**2` under Gaussian returns.

    Returns probability in `[0.0, 1.0]` that the observed per-period Sharpe ratio
    exceeds the expected maximum Sharpe ratio under `n_trials` multiple testing.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 3:
        return 0.0

    std = float(np.std(r, ddof=1))
    if std <= EPS:
        return 0.0

    sr_hat = float(np.mean(r) / std)
    g3 = float(skew(r, bias=False)) if t_len >= 3 else 0.0
    # Raw kurtosis = excess kurtosis + 3
    kappa = float(kurtosis(r, fisher=False, bias=False)) if t_len >= 4 else 3.0

    denom_inner = 1.0 - g3 * sr_hat + ((kappa - 1.0) / 4.0) * (sr_hat**2)
    denom_inner = max(denom_inner, EPS)
    sigma_sr = math.sqrt(denom_inner / float(t_len - 1))

    if n_trials > 1 and sr_variance is not None and sr_variance > EPS:
        z1 = float(norm.ppf(1.0 - 1.0 / float(n_trials)))
        z2 = float(norm.ppf(1.0 - 1.0 / (float(n_trials) * math.e)))
        sr_0 = math.sqrt(float(sr_variance)) * (
            (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
        )
    else:
        sr_0 = 0.0

    z_stat = (sr_hat - sr_0) / max(sigma_sr, EPS)
    return float(np.clip(norm.cdf(z_stat), 0.0, 1.0))


def compute_brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier Skill Score relative to the climatology (base-rate) forecast."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return -1.0

    bs = float(np.mean((p - y) ** 2))
    base_rate = float(np.mean(y))
    bs_ref = float(np.mean((base_rate - y) ** 2))
    if bs_ref <= EPS:
        return 0.0
    return float(1.0 - (bs / bs_ref))


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over `n_bins` equal-width bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 1.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (float(count) / float(n)) * abs(acc - conf)

    return float(np.clip(ece, 0.0, 1.0))


def compute_spiegelhalter_z(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Spiegelhalter's Z-statistic for probability calibration."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        return 0.0

    num = float(np.sum((y - p) * (1.0 - 2.0 * p)))
    var = float(np.sum(((1.0 - 2.0 * p) ** 2) * p * (1.0 - p)))
    if var <= EPS:
        return 0.0
    return float(num / math.sqrt(var))


def compute_portfolio_bar_returns(
    probs: np.ndarray,
    net_returns: np.ndarray,
    event_times: pd.Series | np.ndarray,
    decision_threshold: float = 0.50,
    passed_gate: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Aggregate equal-weight strategy returns per unique timestamp and infer periods/year."""
    p = np.asarray(probs, dtype=np.float64)
    r = np.asarray(net_returns, dtype=np.float64)
    if passed_gate is not None:
        pos = np.asarray(passed_gate, dtype=bool).astype(np.float64)
    else:
        pos = (p >= decision_threshold).astype(np.float64)

    ts = pd.to_datetime(event_times, utc=True).dt.as_unit("us")
    ts_us = ts.astype("int64").to_numpy(copy=False)

    df_tmp = pd.DataFrame({"t": ts_us, "ret": pos * r})
    grouped = df_tmp.groupby("t", sort=True)["ret"].mean()
    bar_rets = grouped.to_numpy(dtype=np.float64)
    unique_t = grouped.index.to_numpy(dtype=np.int64)

    periods_per_year = 8760.0
    if len(unique_t) >= 2:
        diffs = np.diff(unique_t)
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) > 0:
            median_sec = float(np.median(pos_diffs)) / 1_000_000.0
            if median_sec > 0.0:
                periods_per_year = (365.0 * 24.0 * 3600.0) / median_sec

    return bar_rets, periods_per_year


def compute_holdout_sharpe(
    probs: np.ndarray,
    net_returns: np.ndarray,
    event_times: pd.Series | np.ndarray,
    decision_threshold: float = 0.50,
    passed_gate: np.ndarray | None = None,
) -> float:
    """Compute annualized post-cost Holdout Sharpe ratio."""
    bar_rets, periods_per_year = compute_portfolio_bar_returns(
        probs=probs,
        net_returns=net_returns,
        event_times=event_times,
        decision_threshold=decision_threshold,
        passed_gate=passed_gate,
    )
    if len(bar_rets) < 2:
        return 0.0
    std = float(np.std(bar_rets, ddof=1))
    if std <= EPS:
        return 0.0
    return float((np.mean(bar_rets) / std) * math.sqrt(periods_per_year))


def compute_holdout_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Holdout ROC-AUC, returning 0.5 if only one class is present."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    return float(np.clip(roc_auc_score(y, p), 0.0, 1.0))


def compute_n_effective_holdout(
    holdout_sample_weights: np.ndarray | None,
    n_samples: int,
    avg_uniqueness: float,
) -> float | None:
    """Compute overlap/uniqueness-weighted effective independent holdout sample count."""
    if n_samples <= 0:
        return None
    if holdout_sample_weights is not None and len(holdout_sample_weights) > 0:
        w = np.asarray(holdout_sample_weights, dtype=np.float64)
        w = w[np.isfinite(w)]
        raw = float(np.sum(np.clip(w, 0.0, 1.0))) if len(w) > 0 else float(n_samples) * float(avg_uniqueness)
    else:
        raw = float(n_samples) * float(np.clip(avg_uniqueness, 0.0, 1.0))
    return float(np.clip(raw, 1.0, float(n_samples)))


def compute_ece_ci_95(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_effective: float | None = None,
    n_bins: int = 10,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Compute deterministic 95% bootstrap uncertainty interval for holdout ECE.

    Uses effective sample size `max(10, round(n_effective))` to avoid artificially
    narrow confidence intervals under overlapping Triple-Barrier labels.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return None

    m = max(10, int(round(n_effective))) if n_effective is not None else max(10, n)
    rng = np.random.default_rng(seed)
    boot_eces = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=m)
        boot_eces[b] = compute_ece(y[idx], p[idx], n_bins=n_bins)

    lo, hi = np.quantile(boot_eces, [0.025, 0.975])
    lo_f = float(np.clip(lo, 0.0, 1.0))
    hi_f = float(np.clip(hi, lo_f, 1.0))
    return (round(lo_f, 6), round(hi_f, 6))


def compute_sharpe_se(
    annualized_sharpe: float,
    event_times: pd.Series | np.ndarray,
) -> float | None:
    """Compute Lo (2002) annualized Sharpe standard error `sqrt((1 + 0.5 * SR^2) / T_years)`.

    Returns `None` safely if the holdout span `T_years <= 0` or has insufficient timestamps.
    """
    if not math.isfinite(annualized_sharpe):
        return None
    ts = pd.DatetimeIndex(pd.to_datetime(event_times, utc=True)).as_unit("us")
    ts_us = ts.asi8
    if len(ts_us) < 2:
        return None
    span_us = int(np.max(ts_us)) - int(np.min(ts_us))
    if span_us <= 0:
        return None
    t_years = float(span_us) / (365.0 * 24.0 * 3600.0 * 1_000_000.0)
    if t_years <= 0.0:
        return None
    se = math.sqrt((1.0 + 0.5 * (float(annualized_sharpe) ** 2)) / t_years)
    return round(float(se), 6)


def build_firewall_metrics(
    *,
    is_trial_scores: np.ndarray,
    oos_trial_scores: np.ndarray,
    oof_bar_returns: np.ndarray,
    holdout_y: np.ndarray,
    holdout_calibrated_probs: np.ndarray,
    holdout_net_returns: np.ndarray,
    holdout_event_times: pd.Series | np.ndarray,
    purge_ratio: float,
    avg_uniqueness: float,
    decision_threshold: float = 0.50,
    holdout_passed_gate: np.ndarray | None = None,
    holdout_sample_weights: np.ndarray | None = None,
) -> FirewallMetrics:
    """Compute all quantitative metrics and validate via `FirewallMetrics` contract."""
    pbo = compute_pbo(is_trial_scores, oos_trial_scores)

    n_trials = int(oos_trial_scores.shape[1]) if oos_trial_scores.ndim == 2 else 1
    sr_var = (
        float(np.var(np.mean(oos_trial_scores, axis=0), ddof=1))
        if n_trials > 1
        else 0.0
    )
    dsr = compute_dsr(oof_bar_returns, n_trials=n_trials, sr_variance=sr_var)

    bss = compute_brier_skill_score(holdout_y, holdout_calibrated_probs)
    ece = compute_ece(holdout_y, holdout_calibrated_probs, n_bins=10)
    spiegelhalter_z = compute_spiegelhalter_z(holdout_y, holdout_calibrated_probs)
    holdout_sharpe = compute_holdout_sharpe(
        probs=holdout_calibrated_probs,
        net_returns=holdout_net_returns,
        event_times=holdout_event_times,
        decision_threshold=decision_threshold,
        passed_gate=holdout_passed_gate,
    )
    holdout_auc = compute_holdout_auc(holdout_y, holdout_calibrated_probs)

    n_eff = compute_n_effective_holdout(
        holdout_sample_weights=holdout_sample_weights,
        n_samples=len(holdout_y),
        avg_uniqueness=avg_uniqueness,
    )
    ece_ci = compute_ece_ci_95(
        holdout_y,
        holdout_calibrated_probs,
        n_effective=n_eff,
        n_bins=10,
        n_boot=400,
        seed=42,
    )
    sharpe_se = compute_sharpe_se(
        annualized_sharpe=holdout_sharpe,
        event_times=holdout_event_times,
    )

    return FirewallMetrics(
        pbo=round(float(pbo), 6),
        dsr=round(float(dsr), 6),
        bss=round(float(bss), 6),
        ece=round(float(ece), 6),
        spiegelhalter_z=round(float(spiegelhalter_z), 6),
        purge_ratio=round(float(np.clip(purge_ratio, 0.0, 1.0)), 6),
        avg_uniqueness=round(float(np.clip(avg_uniqueness, 0.0, 1.0)), 6),
        holdout_sharpe=round(float(holdout_sharpe), 6),
        holdout_auc=round(float(holdout_auc), 6),
        n_effective_holdout=round(float(n_eff), 6) if n_eff is not None else None,
        ece_ci_95=ece_ci,
        sharpe_se=sharpe_se,
    )
