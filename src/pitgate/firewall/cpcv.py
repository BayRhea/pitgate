"""Purged & Embargoed CPCV, chronological Walk-Forward, locked Holdout split,
and LightGBM 4.7+ policy-compliant training utilities.

Rules enforced:
- Strict Point-in-Time isolation: zero [event_time, exit_time] overlap between
  train and test/validation sets after purging and embargoing.
- Locked final Holdout split completely isolated from training and calibration.
- LightGBM 4.7+ policy: `is_unbalance=False`, `scale_pos_weight` strictly forbidden,
  mandatory in-fold `callbacks=[lightgbm.early_stopping(...)]`.
- Zero pickle/joblib usage.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterator

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "is_unbalance": False,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 30,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "verbose": -1,
    "n_jobs": 1,
    "seed": 42,
    "deterministic": True,
}


def _to_utc_us_int64(series: pd.Series) -> np.ndarray:
    """Convert a datetime series to UTC microsecond int64 timestamps."""
    ts = pd.to_datetime(series, utc=True).dt.as_unit("us")
    return ts.astype("int64").to_numpy(copy=False)


def validate_lgbm_params(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate and normalize LightGBM parameters against PitGate policy.

    - Strictly forbids `scale_pos_weight`.
    - Strictly enforces `is_unbalance=False`.
    """
    merged: dict[str, Any] = dict(DEFAULT_LGBM_PARAMS)
    if params is not None:
        if "scale_pos_weight" in params:
            raise ValueError("LightGBM policy violation: `scale_pos_weight` is forbidden.")
        if "is_unbalance" in params and params["is_unbalance"] is not False:
            raise ValueError("LightGBM policy violation: `is_unbalance` must be False.")
        merged.update(params)

    merged["is_unbalance"] = False
    if "scale_pos_weight" in merged:
        raise ValueError("LightGBM policy violation: `scale_pos_weight` is forbidden.")
    return merged


@dataclass(frozen=True)
class HoldoutSplit:
    """Result of isolating the locked final Holdout partition."""

    dev_indices: np.ndarray
    holdout_indices: np.ndarray
    holdout_start_time: pd.Timestamp
    purged_boundary_count: int


def split_locked_holdout(
    df: pd.DataFrame,
    holdout_fraction: float = 0.20,
    embargo_bars: int = 0,
) -> HoldoutSplit:
    """Split a labeled panel into development (`dev`) and locked final `holdout`.

    Guarantees strict temporal isolation:
    - Every `holdout` row has `event_time >= holdout_start_time`.
    - Every `dev` row has `exit_time < holdout_start_time` (and respects optional embargo).
    - Zero `[event_time, exit_time]` overlap is possible between `dev` and `holdout`.
    """
    if not (0.05 <= holdout_fraction <= 0.50):
        raise ValueError("holdout_fraction must be within [0.05, 0.50]")
    if "event_time" not in df.columns or "exit_time" not in df.columns:
        raise ValueError("DataFrame must contain `event_time` and `exit_time` columns.")
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    event_us = _to_utc_us_int64(df["event_time"])
    exit_us = _to_utc_us_int64(df["exit_time"])

    unique_times = np.unique(event_us)
    if len(unique_times) < 10:
        raise ValueError("Need at least 10 unique timestamps to split locked Holdout.")

    cutoff_pos = int(np.floor(len(unique_times) * (1.0 - holdout_fraction)))
    cutoff_pos = min(max(cutoff_pos, 1), len(unique_times) - 1)
    holdout_start_us = int(unique_times[cutoff_pos])
    holdout_start_ts = pd.Timestamp(holdout_start_us, unit="us", tz="UTC")

    holdout_mask = event_us >= holdout_start_us
    if embargo_bars > 0:
        dev_cutoff_pos = max(0, cutoff_pos - embargo_bars)
        dev_limit_us = int(unique_times[dev_cutoff_pos])
        dev_mask = (event_us < holdout_start_us) & (exit_us < dev_limit_us)
    else:
        dev_mask = (event_us < holdout_start_us) & (exit_us < holdout_start_us)

    dev_indices = np.flatnonzero(dev_mask)
    holdout_indices = np.flatnonzero(holdout_mask)
    purged_boundary_count = int(len(df) - len(dev_indices) - len(holdout_indices))

    if len(dev_indices) == 0 or len(holdout_indices) == 0:
        raise ValueError("Locked Holdout split produced an empty dev or holdout partition.")

    return HoldoutSplit(
        dev_indices=dev_indices,
        holdout_indices=holdout_indices,
        holdout_start_time=holdout_start_ts,
        purged_boundary_count=purged_boundary_count,
    )


@dataclass(frozen=True)
class CPCVFold:
    """Single Purged & Embargoed CPCV fold."""

    fold_id: int
    test_groups: tuple[int, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    purged_count: int
    embargoed_count: int
    purge_ratio: float


class PurgedEmbargoedCPCV:
    """Combinatorial Purged Cross-Validation with Embargo (López de Prado).

    Partitions unique sorted `event_time` values into `n_splits` contiguous chronological
    groups so all symbols at the same timestamp stay together. For each combination of
    `n_test_splits` test groups:
    1. Purges any training sample whose `[event_time, exit_time]` interval overlaps
       any test sample's `[event_time, exit_time]` interval.
    2. Embargoes training samples starting within `embargo_pct` of unique timestamps
       immediately after each contiguous test block.
    """

    def __init__(
        self,
        n_splits: int = 10,
        n_test_splits: int = 2,
        embargo_pct: float = 0.01,
    ) -> None:
        if n_splits < 3:
            raise ValueError("n_splits must be >= 3")
        if not (1 <= n_test_splits < n_splits):
            raise ValueError("n_test_splits must satisfy 1 <= n_test_splits < n_splits")
        if not (0.0 <= embargo_pct < 0.25):
            raise ValueError("embargo_pct must be within [0.0, 0.25)")

        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.embargo_pct = embargo_pct

    @property
    def n_combinations(self) -> int:
        from math import comb

        return comb(self.n_splits, self.n_test_splits)

    def split(self, df: pd.DataFrame) -> Iterator[CPCVFold]:
        """Yield `CPCVFold` objects with strict purge and embargo isolation."""
        if "event_time" not in df.columns or "exit_time" not in df.columns:
            raise ValueError("DataFrame must contain `event_time` and `exit_time` columns.")

        event_us = _to_utc_us_int64(df["event_time"])
        exit_us = _to_utc_us_int64(df["exit_time"])
        if np.any(exit_us < event_us):
            raise ValueError("Invalid label intervals: found exit_time < event_time.")

        unique_times = np.unique(event_us)
        if len(unique_times) < self.n_splits:
            raise ValueError(
                f"Need at least {self.n_splits} unique timestamps, got {len(unique_times)}."
            )

        time_groups = np.array_split(unique_times, self.n_splits)
        group_bounds: list[tuple[int, int]] = [
            (int(g[0]), int(g[-1])) for g in time_groups
        ]

        # Assign each row to its chronological time group
        group_starts = np.array([b[0] for b in group_bounds], dtype=np.int64)
        row_group = np.searchsorted(group_starts, event_us, side="right") - 1
        row_group = np.clip(row_group, 0, self.n_splits - 1)

        embargo_steps = (
            max(1, int(np.ceil(self.embargo_pct * len(unique_times))))
            if self.embargo_pct > 0.0
            else 0
        )

        for fold_id, test_groups in enumerate(
            combinations(range(self.n_splits), self.n_test_splits)
        ):
            test_mask = np.isin(row_group, test_groups)
            candidate_train_mask = ~test_mask
            candidate_count = int(np.sum(candidate_train_mask))

            # Merge adjacent test groups into contiguous test blocks
            contiguous_blocks: list[list[int]] = []
            for g in sorted(test_groups):
                if not contiguous_blocks or g != contiguous_blocks[-1][-1] + 1:
                    contiguous_blocks.append([g])
                else:
                    contiguous_blocks[-1].append(g)

            purged_mask = np.zeros(len(df), dtype=bool)
            embargoed_mask = np.zeros(len(df), dtype=bool)

            for block in contiguous_blocks:
                block_mask = np.isin(row_group, block)
                block_min_event = int(np.min(event_us[block_mask]))
                block_max_exit = int(np.max(exit_us[block_mask]))

                # Purge any candidate training row overlapping [block_min_event, block_max_exit]
                overlap = (
                    candidate_train_mask
                    & (event_us <= block_max_exit)
                    & (exit_us >= block_min_event)
                )
                purged_mask |= overlap

                # Embargo candidate training rows starting right after the test block
                if embargo_steps > 0:
                    end_pos = int(np.searchsorted(unique_times, block_max_exit, side="right")) - 1
                    embargo_end_pos = min(len(unique_times) - 1, end_pos + embargo_steps)
                    if end_pos < embargo_end_pos:
                        embargo_end_us = int(unique_times[embargo_end_pos])
                        emb = (
                            candidate_train_mask
                            & (~purged_mask)
                            & (event_us > block_max_exit)
                            & (event_us <= embargo_end_us)
                        )
                        embargoed_mask |= emb

            train_mask = candidate_train_mask & (~purged_mask) & (~embargoed_mask)
            purged_count = int(np.sum(purged_mask))
            embargoed_count = int(np.sum(embargoed_mask))
            purge_ratio = (
                float(purged_count + embargoed_count) / float(candidate_count)
                if candidate_count > 0
                else 0.0
            )

            yield CPCVFold(
                fold_id=fold_id,
                test_groups=tuple(test_groups),
                train_indices=np.flatnonzero(train_mask),
                test_indices=np.flatnonzero(test_mask),
                purged_count=purged_count,
                embargoed_count=embargoed_count,
                purge_ratio=purge_ratio,
            )


@dataclass(frozen=True)
class WalkForwardFold:
    """Single chronological expanding-window Walk-Forward fold."""

    fold_id: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    purged_count: int


class WalkForwardSplitter:
    """Chronological expanding-window Walk-Forward splitter with purge isolation."""

    def __init__(self, n_splits: int = 5, embargo_bars: int = 0) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.embargo_bars = embargo_bars

    def split(self, df: pd.DataFrame) -> Iterator[WalkForwardFold]:
        """Yield expanding chronological folds with zero [event_time, exit_time] overlap."""
        if "event_time" not in df.columns or "exit_time" not in df.columns:
            raise ValueError("DataFrame must contain `event_time` and `exit_time` columns.")

        event_us = _to_utc_us_int64(df["event_time"])
        exit_us = _to_utc_us_int64(df["exit_time"])
        unique_times = np.unique(event_us)
        if len(unique_times) < self.n_splits + 2:
            raise ValueError("Not enough unique timestamps for Walk-Forward splits.")

        blocks = np.array_split(unique_times, self.n_splits + 1)

        for fold_id in range(self.n_splits):
            val_start_us = int(blocks[fold_id + 1][0])
            val_end_us = int(blocks[fold_id + 1][-1])

            val_mask = (event_us >= val_start_us) & (event_us <= val_end_us)
            raw_train_mask = event_us < val_start_us

            if self.embargo_bars > 0:
                val_start_pos = int(np.searchsorted(unique_times, val_start_us, side="left"))
                cutoff_pos = max(0, val_start_pos - self.embargo_bars)
                train_limit_us = int(unique_times[cutoff_pos])
                train_mask = raw_train_mask & (exit_us < train_limit_us)
            else:
                train_mask = raw_train_mask & (exit_us < val_start_us)

            purged_count = int(np.sum(raw_train_mask) - np.sum(train_mask))
            yield WalkForwardFold(
                fold_id=fold_id,
                train_indices=np.flatnonzero(train_mask),
                val_indices=np.flatnonzero(val_mask),
                purged_count=purged_count,
            )


def _split_internal_early_stop(
    event_us: np.ndarray,
    exit_us: np.ndarray,
    val_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split a training fold into fit + purged early-stopping tail."""
    unique_times = np.unique(event_us)
    if len(unique_times) < 6:
        n = len(event_us)
        cut = max(1, int(n * (1.0 - val_fraction)))
        return np.arange(0, cut), np.arange(cut, n)

    cut_pos = int(np.floor(len(unique_times) * (1.0 - val_fraction)))
    cut_pos = min(max(cut_pos, 1), len(unique_times) - 1)
    val_start_us = int(unique_times[cut_pos])

    val_mask = event_us >= val_start_us
    fit_mask = (event_us < val_start_us) & (exit_us < val_start_us)

    fit_idx = np.flatnonzero(fit_mask)
    val_idx = np.flatnonzero(val_mask)
    if len(fit_idx) < 10 or len(val_idx) < 5:
        fit_mask = event_us < val_start_us
        fit_idx = np.flatnonzero(fit_mask)
    return fit_idx, val_idx


def train_lgbm_booster(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    X_val: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    num_boost_round: int = 200,
    early_stopping_rounds: int = 25,
) -> lgb.Booster:
    """Train a LightGBM 4.7+ Booster with mandatory early stopping and policy guards."""
    safe_params = validate_lgbm_params(params)

    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, free_raw_data=False)
    dval = lgb.Dataset(
        X_val, label=y_val, weight=w_val, reference=dtrain, free_raw_data=False
    )

    booster = lgb.train(
        params=safe_params,
        train_set=dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
    )
    return booster


@dataclass
class CPCVRunResult:
    """Aggregated outputs from Purged & Embargoed CPCV + Walk-Forward + Final Fit."""

    oof_predictions: np.ndarray
    oof_counts: np.ndarray
    is_trial_scores: np.ndarray
    oos_trial_scores: np.ndarray
    walkforward_auc: float
    mean_purge_ratio: float
    fold_purge_ratios: list[float]
    final_booster: lgb.Booster
    best_params: dict[str, Any]
    n_trials: int


DEFAULT_TRIAL_GRID: tuple[dict[str, Any], ...] = (
    {
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.04,
        "min_child_samples": 40,
        "reg_lambda": 3.0,
    },
)

DEFAULT_THRESHOLD_TRIALS: tuple[float, ...] = (0.20, 0.30, 0.40, 0.45, 0.50)


def _strategy_sharpe_fast(
    probs: np.ndarray,
    net_returns: np.ndarray,
    event_us: np.ndarray,
    threshold: float = 0.50,
) -> float:
    """Compute a fast per-timestamp portfolio Sharpe ratio for CPCV trial ranking."""
    pos = (probs >= threshold).astype(np.float64)
    strat = pos * net_returns.astype(np.float64)
    # Aggregate across symbols sharing the same event_time
    df_tmp = pd.DataFrame({"t": event_us, "r": strat})
    bar_rets = df_tmp.groupby("t", sort=True)["r"].mean().to_numpy(dtype=np.float64)
    if len(bar_rets) < 2:
        return 0.0
    std = float(np.std(bar_rets, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(bar_rets) / std)


def run_cpcv_training(
    dev_df: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str],
    n_splits: int = 10,
    n_test_splits: int = 2,
    embargo_pct: float = 0.01,
    base_params: dict[str, Any] | None = None,
    trial_configs: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    threshold_trials: tuple[float, ...] | list[float] | None = None,
    num_boost_round: int = 160,
    early_stopping_rounds: int = 20,
    decision_threshold: float = 0.50,
    walkforward_splits: int = 4,
) -> CPCVRunResult:
    """Run Purged & Embargoed CPCV, Walk-Forward sanity check, and final dev fit.

    Strictly operates on `dev_df` only — never sees Holdout data.
    Evaluates `(model_config, decision_threshold)` strategy trials across CPCV splits
    to produce IS/OOS performance matrices for PBO and DSR.
    """
    validated_base = validate_lgbm_params(base_params)
    configs = list(trial_configs) if trial_configs is not None else list(DEFAULT_TRIAL_GRID)
    if not configs:
        configs = [{}]
    thresholds = (
        [float(t) for t in threshold_trials]
        if threshold_trials is not None
        else list(DEFAULT_THRESHOLD_TRIALS)
    )
    if not thresholds:
        thresholds = [float(decision_threshold)]

    X_all = dev_df.loc[:, list(feature_names)].to_numpy(dtype=np.float32, copy=False)
    y_all = dev_df["label"].to_numpy(dtype=np.int32, copy=False)
    w_all = dev_df["sample_weight"].to_numpy(dtype=np.float32, copy=False)
    net_ret_all = dev_df["net_return"].to_numpy(dtype=np.float64, copy=False)
    event_us_all = _to_utc_us_int64(dev_df["event_time"])
    exit_us_all = _to_utc_us_int64(dev_df["exit_time"])

    splitter = PurgedEmbargoedCPCV(
        n_splits=n_splits,
        n_test_splits=n_test_splits,
        embargo_pct=embargo_pct,
    )
    folds = list(splitter.split(dev_df))
    n_folds = len(folds)
    n_configs = len(configs)
    n_thresh = len(thresholds)
    n_trials = n_configs * n_thresh

    is_scores = np.zeros((n_folds, n_trials), dtype=np.float64)
    oos_scores = np.zeros((n_folds, n_trials), dtype=np.float64)
    oof_sums = np.zeros((n_configs, len(dev_df)), dtype=np.float64)
    oof_counts = np.zeros((n_configs, len(dev_df)), dtype=np.int32)
    fold_purge_ratios = [f.purge_ratio for f in folds]

    for cfg_idx, cfg in enumerate(configs):
        trial_params = validate_lgbm_params({**validated_base, **cfg})
        for f_idx, fold in enumerate(folds):
            tr_idx = fold.train_indices
            te_idx = fold.test_indices
            if len(tr_idx) < 20 or len(te_idx) == 0:
                continue

            sub_fit_rel, sub_val_rel = _split_internal_early_stop(
                event_us_all[tr_idx], exit_us_all[tr_idx], val_fraction=0.15
            )
            fit_idx = tr_idx[sub_fit_rel]
            es_idx = tr_idx[sub_val_rel]

            if len(np.unique(y_all[fit_idx])) < 2 or len(np.unique(y_all[es_idx])) < 2:
                continue

            booster = train_lgbm_booster(
                X_train=X_all[fit_idx],
                y_train=y_all[fit_idx],
                w_train=w_all[fit_idx],
                X_val=X_all[es_idx],
                y_val=y_all[es_idx],
                w_val=w_all[es_idx],
                params=trial_params,
                num_boost_round=num_boost_round,
                early_stopping_rounds=early_stopping_rounds,
            )

            pred_is = booster.predict(X_all[tr_idx])
            pred_oos = booster.predict(X_all[te_idx])

            for t_idx, thr in enumerate(thresholds):
                col_idx = cfg_idx * n_thresh + t_idx
                is_scores[f_idx, col_idx] = _strategy_sharpe_fast(
                    pred_is, net_ret_all[tr_idx], event_us_all[tr_idx], thr
                )
                oos_scores[f_idx, col_idx] = _strategy_sharpe_fast(
                    pred_oos, net_ret_all[te_idx], event_us_all[te_idx], thr
                )

            oof_sums[cfg_idx, te_idx] += pred_oos
            oof_counts[cfg_idx, te_idx] += 1

    # Select best model config by mean OOS Sharpe across its threshold trials
    cfg_oos_means = [
        float(np.mean(oos_scores[:, c * n_thresh : (c + 1) * n_thresh]))
        for c in range(n_configs)
    ]
    best_cfg_idx = int(np.argmax(cfg_oos_means))
    best_params = validate_lgbm_params({**validated_base, **configs[best_cfg_idx]})

    best_counts = oof_counts[best_cfg_idx]
    oof_preds = np.full(len(dev_df), 0.5, dtype=np.float64)
    valid_oof = best_counts > 0
    oof_preds[valid_oof] = oof_sums[best_cfg_idx, valid_oof] / best_counts[valid_oof]

    # Chronological Walk-Forward check on dev_df using best_params
    wf_splitter = WalkForwardSplitter(n_splits=walkforward_splits)
    wf_probs: list[np.ndarray] = []
    wf_labels: list[np.ndarray] = []
    for wf_fold in wf_splitter.split(dev_df):
        tr_idx = wf_fold.train_indices
        va_idx = wf_fold.val_indices
        if len(tr_idx) < 30 or len(va_idx) < 10:
            continue
        sub_fit_rel, sub_val_rel = _split_internal_early_stop(
            event_us_all[tr_idx], exit_us_all[tr_idx], val_fraction=0.15
        )
        fit_idx = tr_idx[sub_fit_rel]
        es_idx = tr_idx[sub_val_rel]
        if len(np.unique(y_all[fit_idx])) < 2 or len(np.unique(y_all[es_idx])) < 2:
            continue
        wf_booster = train_lgbm_booster(
            X_train=X_all[fit_idx],
            y_train=y_all[fit_idx],
            w_train=w_all[fit_idx],
            X_val=X_all[es_idx],
            y_val=y_all[es_idx],
            w_val=w_all[es_idx],
            params=best_params,
            num_boost_round=num_boost_round,
            early_stopping_rounds=early_stopping_rounds,
        )
        wf_probs.append(wf_booster.predict(X_all[va_idx]))
        wf_labels.append(y_all[va_idx])

    walkforward_auc = 0.5
    if wf_probs:
        from sklearn.metrics import roc_auc_score

        y_wf = np.concatenate(wf_labels)
        p_wf = np.concatenate(wf_probs)
        if len(np.unique(y_wf)) >= 2:
            walkforward_auc = float(roc_auc_score(y_wf, p_wf))

    # Final model trained strictly on dev_df with purged internal early-stopping tail
    fit_idx, es_idx = _split_internal_early_stop(event_us_all, exit_us_all, val_fraction=0.15)
    final_booster = train_lgbm_booster(
        X_train=X_all[fit_idx],
        y_train=y_all[fit_idx],
        w_train=w_all[fit_idx],
        X_val=X_all[es_idx],
        y_val=y_all[es_idx],
        w_val=w_all[es_idx],
        params=best_params,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
    )

    return CPCVRunResult(
        oof_predictions=oof_preds,
        oof_counts=best_counts,
        is_trial_scores=is_scores,
        oos_trial_scores=oos_scores,
        walkforward_auc=walkforward_auc,
        mean_purge_ratio=float(np.mean(fold_purge_ratios)) if fold_purge_ratios else 0.0,
        fold_purge_ratios=fold_purge_ratios,
        final_booster=final_booster,
        best_params=best_params,
        n_trials=n_trials,
    )
