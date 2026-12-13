"""Overfitting Firewall policy gate, built-in causality canary, EAS-compatible
SHA-256 AuditCertificate generator, and APPROVED-only LightGBM .txt + JSON bundler.

Rules enforced:
- Reads thresholds from `specs/audit_policy.yaml` without relaxation.
- Built-in 1000x future-corruption causality check: any feature leakage forces
  `status = "REJECTED"` with reason `"leakage_canary_failed"` regardless of Sharpe/AUC.
- `certificate_sha256` computed over canonical JSON (`sort_keys=True`, excluding
  `certificate_sha256`).
- `APPROVED` models write `model.txt` (LightGBM Booster) + `bundle.json` (calibrator,
  `feature_schema_sha256`, dev `[p05, p95]` quantiles) + `audit_certificate.json`.
- `REJECTED` models NEVER write an approved model bundle (`model.txt` / `bundle.json`).
- Zero pickle/joblib and zero LLM SDK imports.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.core.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
    compute_features,
)
from pitgate.core.labeling import triple_barrier_label
from pitgate.firewall.calibrator import ProbabilityCalibrator
from pitgate.firewall.cpcv import (
    CPCVRunResult,
    run_cpcv_training,
    split_locked_holdout,
)
from pitgate.firewall.metrics import (
    build_firewall_metrics,
    compute_portfolio_bar_returns,
)
from specs.contracts import (
    OPTIONAL_UNCERTAINTY_METRIC_FIELDS,
    AuditCertificate,
    FirewallMetrics,
)

def _resolve_default_policy_path() -> Path:
    """Resolve `specs/audit_policy.yaml` from repo root, falling back to packaged `specs`."""
    repo_policy = Path(__file__).resolve().parents[3] / "specs" / "audit_policy.yaml"
    if repo_policy.is_file():
        return repo_policy
    try:
        import specs.contracts as _contracts

        pkg_policy = Path(_contracts.__file__).resolve().parent / "audit_policy.yaml"
        if pkg_policy.is_file():
            return pkg_policy
    except Exception:
        pass
    return repo_policy


DEFAULT_POLICY_PATH: Path = _resolve_default_policy_path()
_PLACEHOLDER_SHA256: str = "0" * 64


def _canonical_json(obj: Any) -> str:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def load_audit_policy(policy_path: Path | str | None = None) -> tuple[dict[str, float], str]:
    """Load `specs/audit_policy.yaml` thresholds and compute exact file SHA-256."""
    path = Path(policy_path) if policy_path is not None else DEFAULT_POLICY_PATH
    raw_bytes = path.read_bytes()
    policy_sha256 = _sha256_bytes(raw_bytes)
    parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict) or "thresholds" not in parsed:
        raise ValueError(f"Invalid audit policy YAML at {path}")
    thresholds = {str(k): float(v) for k, v in parsed["thresholds"].items()}
    return thresholds, policy_sha256


def run_causality_canary(
    raw_df: pd.DataFrame,
    feature_fn: Callable[[pd.DataFrame], pd.DataFrame] = compute_features,
    feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES,
    corruption_multiplier: float = 1000.0,
    cutoff_fraction: float = 0.70,
    atol: float = 1e-6,
) -> tuple[bool, str | None]:
    """1000x future-corruption causality check.

    Corrupts all OHLCV and `funding_rate` values strictly after `cutoff_time` by
    `corruption_multiplier` and verifies every pre-cutoff feature value is invariant.
    """
    if raw_df.empty or "event_time" not in raw_df.columns:
        return False, "leakage_canary_failed"

    ts = pd.to_datetime(raw_df["event_time"], utc=True).dt.as_unit("us")
    unique_ts = np.unique(ts.astype("int64").to_numpy())
    if len(unique_ts) < 10:
        return False, "leakage_canary_failed"

    cut_pos = int(np.floor(len(unique_ts) * cutoff_fraction))
    cut_pos = min(max(cut_pos, 1), len(unique_ts) - 2)
    cutoff_us = int(unique_ts[cut_pos])
    future_mask = ts.astype("int64").to_numpy() > cutoff_us
    pre_mask = ~future_mask

    feat_orig = feature_fn(raw_df)

    corrupted = raw_df.copy()
    for col in ("open", "high", "low", "close", "volume", "funding_rate"):
        if col in corrupted.columns:
            vals = corrupted[col].to_numpy(dtype=np.float64, copy=True)
            vals[future_mask] = vals[future_mask] * float(corruption_multiplier)
            corrupted[col] = vals

    feat_corr = feature_fn(corrupted)

    for col in feature_names:
        if col not in feat_orig.columns or col not in feat_corr.columns:
            return False, "leakage_canary_failed"
        a = feat_orig.loc[pre_mask, col].to_numpy(dtype=np.float64, copy=False)
        b = feat_corr.loc[pre_mask, col].to_numpy(dtype=np.float64, copy=False)
        if not np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True):
            return False, "leakage_canary_failed"

    return True, None


def evaluate_policy_gates(
    metrics: FirewallMetrics,
    thresholds: dict[str, float],
    causality_passed: bool = True,
) -> list[str]:
    """Evaluate all `specs/audit_policy.yaml` thresholds plus causality canary."""
    reasons: list[str] = []

    if not causality_passed:
        reasons.append("leakage_canary_failed")

    if metrics.pbo > thresholds["pbo_max"]:
        reasons.append(f"pbo_exceeded:{metrics.pbo:.4f}>{thresholds['pbo_max']:.4f}")
    if metrics.dsr < thresholds["dsr_min"]:
        reasons.append(f"dsr_below_min:{metrics.dsr:.4f}<{thresholds['dsr_min']:.4f}")
    if metrics.bss < thresholds["bss_min"]:
        reasons.append(f"bss_below_min:{metrics.bss:.4f}<{thresholds['bss_min']:.4f}")
    if metrics.ece > thresholds["ece_max"]:
        reasons.append(f"ece_exceeded:{metrics.ece:.4f}>{thresholds['ece_max']:.4f}")
    if abs(metrics.spiegelhalter_z) > thresholds["abs_z_max"]:
        reasons.append(
            f"spiegelhalter_z_exceeded:|{metrics.spiegelhalter_z:.4f}|>{thresholds['abs_z_max']:.4f}"
        )
    if metrics.purge_ratio > thresholds["purge_max"]:
        reasons.append(
            f"purge_ratio_exceeded:{metrics.purge_ratio:.4f}>{thresholds['purge_max']:.4f}"
        )
    if metrics.avg_uniqueness < thresholds["uniqueness_min"]:
        reasons.append(
            f"avg_uniqueness_below_min:{metrics.avg_uniqueness:.4f}<{thresholds['uniqueness_min']:.4f}"
        )
    if metrics.holdout_sharpe < thresholds["holdout_sharpe_min"]:
        reasons.append(
            f"holdout_sharpe_below_min:{metrics.holdout_sharpe:.4f}<{thresholds['holdout_sharpe_min']:.4f}"
        )
    if metrics.holdout_auc < thresholds["holdout_auc_min"]:
        reasons.append(
            f"holdout_auc_below_min:{metrics.holdout_auc:.4f}<{thresholds['holdout_auc_min']:.4f}"
        )

    return reasons


def compute_dev_feature_quantiles(
    dev_df: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES,
) -> dict[str, dict[str, float]]:
    """Compute [p05, p95] feature quantiles strictly on the development set."""
    quantiles: dict[str, dict[str, float]] = {}
    for col in feature_names:
        vals = dev_df[col].to_numpy(dtype=np.float64, copy=False)
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            quantiles[col] = {"p05": 0.0, "p95": 0.0}
        else:
            p05, p95 = np.quantile(finite, [0.05, 0.95])
            quantiles[col] = {"p05": round(float(p05), 8), "p95": round(float(p95), 8)}
    return quantiles


def _serialize_certificate_payload(
    cert: AuditCertificate,
    *,
    exclude_signature: bool = False,
) -> dict[str, Any]:
    """Dump AuditCertificate to JSON-compatible dict, omitting ONLY unset uncertainty fields.

    Preserves exact backward compatibility with legacy certificates and browser
    WebCrypto canonical SHA-256 verification.
    """
    exclude = {"certificate_sha256"} if exclude_signature else None
    payload = cert.model_dump(mode="json", exclude=exclude)
    metrics_dict = payload.get("metrics")
    if isinstance(metrics_dict, dict):
        for field_name in OPTIONAL_UNCERTAINTY_METRIC_FIELDS:
            if metrics_dict.get(field_name) is None:
                metrics_dict.pop(field_name, None)
    return payload


def sign_audit_certificate(
    *,
    status: str,
    model_id: str,
    feature_schema_sha256: str,
    policy_sha256: str,
    artifact_sha256: str,
    metrics: FirewallMetrics,
    reasons: list[str],
    issued_at_utc: datetime | None = None,
    certificate_version: str = "0.1",
) -> AuditCertificate:
    """Build and SHA-256 sign an `AuditCertificate` over canonical JSON."""
    ts = issued_at_utc if issued_at_utc is not None else datetime.now(timezone.utc)
    draft = AuditCertificate(
        certificate_version=certificate_version,
        status=status,  # type: ignore[arg-type]
        model_id=model_id,
        feature_schema_sha256=feature_schema_sha256,
        policy_sha256=policy_sha256,
        artifact_sha256=artifact_sha256,
        metrics=metrics,
        reasons=list(reasons),
        issued_at_utc=ts,
        certificate_sha256=_PLACEHOLDER_SHA256,
    )
    unsigned_payload = _serialize_certificate_payload(draft, exclude_signature=True)
    digest = _sha256_text(_canonical_json(unsigned_payload))
    return draft.model_copy(update={"certificate_sha256": digest})


def verify_certificate_signature(cert: AuditCertificate) -> bool:
    """Verify the canonical SHA-256 signature of an `AuditCertificate`."""
    unsigned_payload = _serialize_certificate_payload(cert, exclude_signature=True)
    expected = _sha256_text(_canonical_json(unsigned_payload))
    return cert.certificate_sha256 == expected


@dataclass
class FirewallAuditResult:
    """Complete result of running the Overfitting Firewall end-to-end."""

    certificate: AuditCertificate
    cpcv_result: CPCVRunResult
    calibrator: ProbabilityCalibrator
    causality_passed: bool
    model_path: Path | None
    bundle_path: Path | None
    certificate_path: Path | None


def run_firewall_audit(
    raw_df: pd.DataFrame,
    *,
    model_id: str,
    output_dir: Path | str | None = None,
    policy_path: Path | str | None = None,
    feature_fn: Callable[[pd.DataFrame], pd.DataFrame] = compute_features,
    feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES,
    feature_schema_sha256: str = FEATURE_SCHEMA_SHA256,
    holdout_fraction: float = 0.20,
    n_splits: int = 10,
    n_test_splits: int = 2,
    embargo_pct: float = 0.01,
    max_holding_bars: int = 2,
    pt_mult: float = 2.5,
    sl_mult: float = 2.5,
    cost_bps: float = 15.0,
    calibrator_method: str = "beta",
    uncertainty_margin: float = 0.0,
    decision_threshold: float = 0.50,
    base_lgbm_params: dict[str, Any] | None = None,
    trial_configs: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    num_boost_round: int = 160,
    early_stopping_rounds: int = 20,
    run_causality_check: bool = True,
) -> FirewallAuditResult:
    """Execute the full Overfitting Firewall pipeline on raw OHLCV + funding bars.

    Pipeline:
    1. Optional built-in 1000x future-corruption causality canary on `feature_fn`.
    2. Compute strictly causal features and Triple-Barrier labels.
    3. Isolate locked final Holdout strictly by `exit_time < holdout_start_time`.
    4. Run Purged & Embargoed CPCV + Walk-Forward + final dev fit strictly on `dev`.
    5. Fit pure JSON calibrator strictly on `dev` OOF predictions (never Holdout).
    6. Evaluate calibrated predictions on locked Holdout and compute `FirewallMetrics`.
    7. Evaluate `specs/audit_policy.yaml` thresholds + causality canary.
    8. Sign `AuditCertificate`. Write `model.txt` + `bundle.json` ONLY if `APPROVED`.
    """
    thresholds, policy_sha256 = load_audit_policy(policy_path)

    causality_passed = True
    if run_causality_check:
        causality_passed, _ = run_causality_canary(
            raw_df=raw_df,
            feature_fn=feature_fn,
            feature_names=feature_names,
        )

    feat_df = feature_fn(raw_df)
    label_df = triple_barrier_label(
        raw_df,
        pt_mult=pt_mult,
        sl_mult=sl_mult,
        max_holding_bars=max_holding_bars,
        cost_bps=cost_bps,
    )

    panel = feat_df.copy()
    panel["exit_time"] = label_df["exit_time"].values
    panel["label"] = label_df["label"].values
    panel["net_return"] = label_df["net_return"].values
    panel["sample_weight"] = label_df["sample_weight"].values
    panel["has_forward_bar"] = label_df["has_forward_bar"].values

    # Drop warm-up NaNs and final bar without forward return
    valid_mask = panel["has_forward_bar"].to_numpy(dtype=bool) & panel.loc[
        :, list(feature_names)
    ].notna().all(axis=1).to_numpy(dtype=bool)
    panel = panel.loc[valid_mask].reset_index(drop=True)

    # Locked Holdout isolation
    holdout_split = split_locked_holdout(panel, holdout_fraction=holdout_fraction)
    dev_df = panel.iloc[holdout_split.dev_indices].reset_index(drop=True)
    holdout_df = panel.iloc[holdout_split.holdout_indices].reset_index(drop=True)

    # CPCV + Walk-Forward + Final Booster strictly on dev_df
    cpcv_res = run_cpcv_training(
        dev_df=dev_df,
        feature_names=feature_names,
        n_splits=n_splits,
        n_test_splits=n_test_splits,
        embargo_pct=embargo_pct,
        base_params=base_lgbm_params,
        trial_configs=trial_configs,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
        decision_threshold=decision_threshold,
    )

    # Fit pure JSON calibrator strictly on dev OOF predictions (never Holdout)
    valid_oof = cpcv_res.oof_counts > 0
    calibrator = ProbabilityCalibrator(
        method=calibrator_method,  # type: ignore[arg-type]
        uncertainty_margin=uncertainty_margin,
    )
    calibrator.fit(
        raw_probs=cpcv_res.oof_predictions[valid_oof],
        y_true=dev_df["label"].to_numpy(dtype=np.int32)[valid_oof],
        sample_weight=None,
    )

    # Compute OOF strategy returns for DSR
    oof_cal_gate = calibrator.apply_uncertainty_gate(
        cpcv_res.oof_predictions[valid_oof],
        decision_threshold=decision_threshold,
    )
    oof_bar_returns, _ = compute_portfolio_bar_returns(
        probs=oof_cal_gate.calibrated_probs,
        net_returns=dev_df["net_return"].to_numpy(dtype=np.float64)[valid_oof],
        event_times=dev_df["event_time"].iloc[valid_oof],
        decision_threshold=decision_threshold,
        passed_gate=oof_cal_gate.passed_gate,
    )

    # Locked Holdout evaluation (single untouched pass)
    X_holdout = holdout_df.loc[:, list(feature_names)].to_numpy(dtype=np.float32, copy=False)
    holdout_raw_probs = cpcv_res.final_booster.predict(X_holdout)
    holdout_gate = calibrator.apply_uncertainty_gate(
        holdout_raw_probs,
        decision_threshold=decision_threshold,
    )

    avg_uniqueness = float(np.mean(panel["sample_weight"].to_numpy(dtype=np.float64)))
    metrics = build_firewall_metrics(
        is_trial_scores=cpcv_res.is_trial_scores,
        oos_trial_scores=cpcv_res.oos_trial_scores,
        oof_bar_returns=oof_bar_returns,
        holdout_y=holdout_df["label"].to_numpy(dtype=np.int32),
        holdout_calibrated_probs=holdout_gate.calibrated_probs,
        holdout_net_returns=holdout_df["net_return"].to_numpy(dtype=np.float64),
        holdout_event_times=holdout_df["event_time"],
        purge_ratio=cpcv_res.mean_purge_ratio,
        avg_uniqueness=avg_uniqueness,
        decision_threshold=decision_threshold,
        holdout_passed_gate=holdout_gate.passed_gate,
        holdout_sample_weights=holdout_df["sample_weight"].to_numpy(dtype=np.float64),
    )

    reasons = evaluate_policy_gates(
        metrics=metrics,
        thresholds=thresholds,
        causality_passed=causality_passed,
    )
    status = "APPROVED" if len(reasons) == 0 else "REJECTED"

    model_path: Path | None = None
    bundle_path: Path | None = None
    cert_path: Path | None = None

    if status == "APPROVED":
        quantiles = compute_dev_feature_quantiles(dev_df, feature_names=feature_names)
        model_text = cpcv_res.final_booster.model_to_string()
        bundle_payload = {
            "bundle_version": "0.1",
            "model_id": model_id,
            "model_file": "model.txt",
            "feature_schema_sha256": feature_schema_sha256,
            "feature_names": list(feature_names),
            "policy_sha256": policy_sha256,
            "decision_threshold": float(decision_threshold),
            "calibrator": calibrator.to_dict(),
            "feature_quantiles_p05_p95": quantiles,
            "best_params": cpcv_res.best_params,
        }
        bundle_text = _canonical_json(bundle_payload)

        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            model_path = out_dir / "model.txt"
            bundle_path = out_dir / "bundle.json"
            cpcv_res.final_booster.save_model(str(model_path))
            bundle_path.write_text(bundle_text, encoding="utf-8")
            model_bytes = model_path.read_bytes()
            bundle_bytes = bundle_path.read_bytes()
        else:
            model_bytes = model_text.encode("utf-8")
            bundle_bytes = bundle_text.encode("utf-8")

        artifact_manifest = {
            "bundle.json": _sha256_bytes(bundle_bytes),
            "model.txt": _sha256_bytes(model_bytes),
        }
        artifact_sha256 = _sha256_text(_canonical_json(artifact_manifest))
    else:
        rejected_sentinel = {
            "bundle_written": False,
            "model_id": model_id,
            "status": "REJECTED",
        }
        artifact_sha256 = _sha256_text(_canonical_json(rejected_sentinel))

    certificate = sign_audit_certificate(
        status=status,
        model_id=model_id,
        feature_schema_sha256=feature_schema_sha256,
        policy_sha256=policy_sha256,
        artifact_sha256=artifact_sha256,
        metrics=metrics,
        reasons=reasons,
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cert_path = out_dir / "audit_certificate.json"
        cert_path.write_text(
            _canonical_json(_serialize_certificate_payload(certificate, exclude_signature=False)),
            encoding="utf-8",
        )

    return FirewallAuditResult(
        certificate=certificate,
        cpcv_result=cpcv_res,
        calibrator=calibrator,
        causality_passed=causality_passed,
        model_path=model_path,
        bundle_path=bundle_path,
        certificate_path=cert_path,
    )
