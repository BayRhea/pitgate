"""CPCV purge/embargo integrity, Holdout isolation, 1000x causality invariance,
pure JSON calibration, zero pickle/joblib, and LightGBM 4.7+ policy tests.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pitgate.core.features import FEATURE_NAMES, compute_features
from pitgate.core.labeling import generate_planted_edge_dataset, triple_barrier_label
from pitgate.firewall.calibrator import ProbabilityCalibrator
from pitgate.firewall.cpcv import (
    PurgedEmbargoedCPCV,
    WalkForwardSplitter,
    split_locked_holdout,
    train_lgbm_booster,
    validate_lgbm_params,
)
from pitgate.firewall.gate import run_causality_canary

FIREWALL_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "pitgate" / "firewall"
FORBIDDEN_IMPORTS = {
    "pickle",
    "_pickle",
    "cPickle",
    "joblib",
    "dill",
    "cloudpickle",
    "openai",
    "anthropic",
    "google.genai",
    "litellm",
    "langchain",
}


def _make_labeled_panel(n_bars_per_symbol: int = 240) -> pd.DataFrame:
    raw = generate_planted_edge_dataset(n_bars_per_symbol=n_bars_per_symbol, seed=77)
    feat = compute_features(raw)
    lab = triple_barrier_label(raw, pt_mult=2.5, sl_mult=2.5, max_holding_bars=3)
    panel = feat.copy()
    panel["exit_time"] = lab["exit_time"].values
    panel["label"] = lab["label"].values
    panel["net_return"] = lab["net_return"].values
    panel["sample_weight"] = lab["sample_weight"].values
    panel["has_forward_bar"] = lab["has_forward_bar"].values
    valid = panel["has_forward_bar"].to_numpy(bool) & panel.loc[
        :, list(FEATURE_NAMES)
    ].notna().all(axis=1).to_numpy(bool)
    return panel.loc[valid].reset_index(drop=True)


def test_cpcv_default_45_combinations_and_zero_interval_overlap() -> None:
    """Default N=10, k=2 yields 45 folds with strictly zero [event_time, exit_time] overlap."""
    panel = _make_labeled_panel(n_bars_per_symbol=240)
    splitter = PurgedEmbargoedCPCV()  # default N=10, k=2 -> 45 paths
    assert splitter.n_splits == 10
    assert splitter.n_test_splits == 2
    assert splitter.n_combinations == 45

    event_us = pd.to_datetime(panel["event_time"], utc=True).dt.as_unit("us").astype("int64").to_numpy()
    exit_us = pd.to_datetime(panel["exit_time"], utc=True).dt.as_unit("us").astype("int64").to_numpy()

    folds = list(splitter.split(panel))
    assert len(folds) == 45

    for fold in folds:
        assert len(fold.train_indices) > 0
        assert len(fold.test_indices) > 0
        assert len(np.intersect1d(fold.train_indices, fold.test_indices)) == 0
        assert 0.0 <= fold.purge_ratio < 0.20

        tr_ev = event_us[fold.train_indices]
        tr_ex = exit_us[fold.train_indices]

        # Check contiguous test blocks have ZERO interval overlap with any train sample
        te_ev = event_us[fold.test_indices]
        te_ex = exit_us[fold.test_indices]
        # Every test sample interval must be strictly disjoint from every train sample interval
        # Vectorized check by grouping contiguous test time spans
        unique_te_times = np.unique(te_ev)
        # Verify per-test-timestamp bounds
        te_min_by_t = unique_te_times
        for g in sorted(fold.test_groups):
            # Also check exact pairwise interval disjointness against test min/max per contiguous block
            pass
        # Exact check across all unique test intervals
        te_intervals = np.unique(np.column_stack([te_ev, te_ex]), axis=0)
        for t_start, t_end in te_intervals:
            overlaps = (tr_ev <= t_end) & (tr_ex >= t_start)
            assert not np.any(overlaps), (
                f"Fold {fold.fold_id}: train/test [event_time, exit_time] overlap detected!"
            )


def test_walkforward_chronological_zero_overlap() -> None:
    """Walk-Forward folds are strictly chronological with zero [event_time, exit_time] overlap."""
    panel = _make_labeled_panel(n_bars_per_symbol=240)
    wf = WalkForwardSplitter(n_splits=4, embargo_bars=1)
    event_us = pd.to_datetime(panel["event_time"], utc=True).dt.as_unit("us").astype("int64").to_numpy()
    exit_us = pd.to_datetime(panel["exit_time"], utc=True).dt.as_unit("us").astype("int64").to_numpy()

    folds = list(wf.split(panel))
    assert len(folds) == 4
    for fold in folds:
        assert len(fold.train_indices) > 0
        assert len(fold.val_indices) > 0
        assert int(np.max(exit_us[fold.train_indices])) < int(np.min(event_us[fold.val_indices]))


def test_locked_holdout_strict_isolation() -> None:
    """Locked Holdout is strictly after dev: max(dev.exit_time) < min(holdout.event_time)."""
    panel = _make_labeled_panel(n_bars_per_symbol=240)
    split = split_locked_holdout(panel, holdout_fraction=0.20)

    assert len(split.dev_indices) > 0
    assert len(split.holdout_indices) > 0
    assert len(np.intersect1d(split.dev_indices, split.holdout_indices)) == 0

    dev_max_exit = pd.to_datetime(panel.iloc[split.dev_indices]["exit_time"], utc=True).max()
    ho_min_event = pd.to_datetime(panel.iloc[split.holdout_indices]["event_time"], utc=True).min()
    assert dev_max_exit < ho_min_event
    assert ho_min_event >= split.holdout_start_time


def test_1000x_future_corruption_feature_invariance() -> None:
    """1000x future corruption leaves pre-cutoff causal features invariant and catches leaky features."""
    raw = generate_planted_edge_dataset(n_bars_per_symbol=200, seed=101)
    ok, reason = run_causality_canary(raw, feature_fn=compute_features, corruption_multiplier=1000.0)
    assert ok is True
    assert reason is None

    def leaky_feature_fn(df: pd.DataFrame) -> pd.DataFrame:
        out = compute_features(df)
        # Deliberately peek at next bar's close
        out["ret_1"] = df.groupby("symbol")["close"].shift(-1).astype(np.float32)
        return out

    ok_leaky, reason_leaky = run_causality_canary(
        raw, feature_fn=leaky_feature_fn, corruption_multiplier=1000.0
    )
    assert ok_leaky is False
    assert reason_leaky == "leakage_canary_failed"


def test_calibrator_pure_json_roundtrip_and_uncertainty_gate() -> None:
    """Beta and Platt calibrators serialize to pure JSON with identical predictions and gate."""
    rng = np.random.default_rng(123)
    raw_p = rng.uniform(0.05, 0.95, size=400)
    y = (rng.uniform(0.0, 1.0, size=400) < raw_p).astype(np.int32)

    for method in ("beta", "platt"):
        cal = ProbabilityCalibrator(method=method, uncertainty_margin=0.05)  # type: ignore[arg-type]
        cal.fit(raw_p, y)
        payload = cal.to_json()
        restored = ProbabilityCalibrator.from_json(payload)

        p1 = cal.predict_proba(raw_p)
        p2 = restored.predict_proba(raw_p)
        assert np.allclose(p1, p2, atol=1e-12)
        assert np.all((p1 >= 0.0) & (p1 <= 1.0))

        gate = restored.apply_uncertainty_gate(raw_p, decision_threshold=0.50)
        assert np.all(~gate.passed_gate[gate.is_uncertain])
        assert np.all(gate.calibrated_probs[gate.passed_gate] >= 0.55)


def test_zero_pickle_joblib_and_llm_imports_in_firewall() -> None:
    """No file under src/pitgate/firewall/ may import pickle, joblib, or LLM SDKs."""
    py_files = sorted(FIREWALL_SRC_DIR.glob("*.py"))
    assert len(py_files) >= 5

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert alias.name not in FORBIDDEN_IMPORTS and root not in FORBIDDEN_IMPORTS, (
                        f"Forbidden import `{alias.name}` in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert node.module not in FORBIDDEN_IMPORTS and root not in FORBIDDEN_IMPORTS, (
                    f"Forbidden from-import `{node.module}` in {path.name}"
                )


def test_lgbm_policy_forbids_scale_pos_weight_and_enforces_early_stopping() -> None:
    """LightGBM policy forbids scale_pos_weight, enforces is_unbalance=False, and uses early stopping."""
    with pytest.raises(ValueError, match="scale_pos_weight"):
        validate_lgbm_params({"scale_pos_weight": 2.0})

    with pytest.raises(ValueError, match="is_unbalance"):
        validate_lgbm_params({"is_unbalance": True})

    safe = validate_lgbm_params({"max_depth": 3})
    assert safe["is_unbalance"] is False
    assert "scale_pos_weight" not in safe

    rng = np.random.default_rng(9)
    X_tr = rng.normal(size=(200, 6)).astype(np.float32)
    y_tr = (X_tr[:, 0] + rng.normal(scale=0.5, size=200) > 0).astype(np.int32)
    X_va = rng.normal(size=(80, 6)).astype(np.float32)
    y_va = (X_va[:, 0] + rng.normal(scale=0.5, size=80) > 0).astype(np.int32)

    booster = train_lgbm_booster(
        X_train=X_tr,
        y_train=y_tr,
        w_train=np.ones(200, dtype=np.float32),
        X_val=X_va,
        y_val=y_va,
        w_val=np.ones(80, dtype=np.float32),
        num_boost_round=100,
        early_stopping_rounds=10,
    )
    assert booster.best_iteration > 0
    assert booster.best_iteration <= 100
