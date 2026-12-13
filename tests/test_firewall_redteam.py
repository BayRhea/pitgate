"""Dual-mode Overfitting Firewall verification:
(a) Red-Team runs (pure noise, covert look-ahead data leakage, and leaky feature_fn)
    must be 100% REJECTED with valid SHA-256 certificate and ZERO approved model bundles.
(b) Strictly causal `planted-edge` sandbox run must pass ALL `specs/audit_policy.yaml`
    thresholds (zero relaxation) -> APPROVED + valid SHA-256 certificate + LightGBM `.txt`
    and pure JSON bundle.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pitgate.core.features import FEATURE_NAMES, FEATURE_SCHEMA_SHA256, compute_features
from pitgate.core.labeling import (
    generate_planted_edge_dataset,
    generate_redteam_leaky_dataset,
    generate_redteam_noise_dataset,
)
from pitgate.firewall.calibrator import ProbabilityCalibrator
from pitgate.firewall.gate import (
    run_firewall_audit,
    verify_certificate_signature,
)
from specs.contracts import AuditCertificate


def test_redteam_pure_noise_rejected_without_approved_bundle(tmp_path: Path) -> None:
    """Pure-noise random-walk data must be REJECTED and write no approved model bundle."""
    df = generate_redteam_noise_dataset(n_bars_per_symbol=1200, seed=42)
    out_dir = tmp_path / "redteam_noise"

    result = run_firewall_audit(
        df,
        model_id="redteam-noise-v1",
        output_dir=out_dir,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
    )

    cert = result.certificate
    assert cert.status == "REJECTED"
    assert len(cert.reasons) > 0
    assert verify_certificate_signature(cert) is True

    # Approved model bundle must NOT exist on disk
    assert result.model_path is None
    assert result.bundle_path is None
    assert not (out_dir / "model.txt").exists()
    assert not (out_dir / "bundle.json").exists()
    assert (out_dir / "audit_certificate.json").exists()

    # Reload certificate from JSON and re-verify signature
    reloaded = AuditCertificate.model_validate_json(
        (out_dir / "audit_certificate.json").read_text(encoding="utf-8")
    )
    assert reloaded.status == "REJECTED"
    assert verify_certificate_signature(reloaded) is True


def test_redteam_covert_leaky_dataset_rejected_without_approved_bundle(tmp_path: Path) -> None:
    """Covert look-ahead leakage in dev history must be caught on locked Holdout -> REJECTED."""
    df = generate_redteam_leaky_dataset(n_bars_per_symbol=1200, seed=1337, leak_fraction=0.75)
    out_dir = tmp_path / "redteam_leaky"

    result = run_firewall_audit(
        df,
        model_id="redteam-leaky-v1",
        output_dir=out_dir,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
    )

    cert = result.certificate
    assert cert.status == "REJECTED"
    assert len(cert.reasons) > 0
    assert verify_certificate_signature(cert) is True

    # Approved model bundle must NOT exist on disk
    assert result.model_path is None
    assert result.bundle_path is None
    assert not (out_dir / "model.txt").exists()
    assert not (out_dir / "bundle.json").exists()
    assert (out_dir / "audit_certificate.json").exists()


def test_redteam_leaky_feature_fn_forced_rejected_by_causality_canary(tmp_path: Path) -> None:
    """Even if a leaky feature_fn inflates Sharpe/AUC, built-in 1000x canary forces REJECTED."""
    df = generate_planted_edge_dataset(n_bars_per_symbol=1200, seed=2026)
    out_dir = tmp_path / "redteam_leaky_feat"

    def leaky_feature_fn(raw_df: pd.DataFrame) -> pd.DataFrame:
        out = compute_features(raw_df)
        # Inject future 1-bar forward return into ret_1
        fwd = (
            raw_df.groupby("symbol", sort=False)["close"]
            .transform(lambda s: np.log(s.shift(-1) / s))
            .fillna(0.0)
            .astype(np.float32)
        )
        out["ret_1"] = fwd.values
        return out

    result = run_firewall_audit(
        df,
        model_id="redteam-leaky-feature-fn",
        output_dir=out_dir,
        feature_fn=leaky_feature_fn,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        run_causality_check=True,
    )

    cert = result.certificate
    assert result.causality_passed is False
    assert cert.status == "REJECTED"
    assert "leakage_canary_failed" in cert.reasons
    assert verify_certificate_signature(cert) is True

    # Approved model bundle must NOT exist on disk
    assert result.model_path is None
    assert result.bundle_path is None
    assert not (out_dir / "model.txt").exists()
    assert not (out_dir / "bundle.json").exists()


def test_planted_edge_approved_writes_txt_and_pure_json_bundle(tmp_path: Path) -> None:
    """Strictly causal planted-edge sandbox passes ALL audit_policy.yaml gates -> APPROVED."""
    df = generate_planted_edge_dataset(n_bars_per_symbol=2400, seed=2026)
    out_dir = tmp_path / "planted_edge_approved"

    result = run_firewall_audit(
        df,
        model_id="planted-edge-v1",
        output_dir=out_dir,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        pt_mult=2.5,
        sl_mult=2.5,
    )

    cert = result.certificate
    assert result.causality_passed is True
    assert cert.status == "APPROVED", f"Unexpected rejection reasons: {cert.reasons}"
    assert cert.reasons == []
    assert cert.feature_schema_sha256 == FEATURE_SCHEMA_SHA256
    assert verify_certificate_signature(cert) is True

    # Verify all 3 approved files exist and zero pickle files exist
    model_path = out_dir / "model.txt"
    bundle_path = out_dir / "bundle.json"
    cert_path = out_dir / "audit_certificate.json"
    assert model_path.exists()
    assert bundle_path.exists()
    assert cert_path.exists()
    assert list(out_dir.glob("*.pkl")) == []

    # Verify artifact_sha256 matches exact disk bytes of model.txt + bundle.json
    manifest = {
        "bundle.json": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        "model.txt": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    expected_artifact_sha = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert cert.artifact_sha256 == expected_artifact_sha

    # Verify LightGBM .txt model loads cleanly and predicts valid probabilities
    booster = lgb.Booster(model_file=str(model_path))
    sample_x = np.zeros((4, len(FEATURE_NAMES)), dtype=np.float32)
    raw_preds = booster.predict(sample_x)
    assert raw_preds.shape == (4,)

    # Verify pure JSON bundle contents (calibrator, schema hash, dev [p05, p95] quantiles)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert bundle["feature_schema_sha256"] == FEATURE_SCHEMA_SHA256
    assert bundle["feature_names"] == list(FEATURE_NAMES)
    assert set(bundle["feature_quantiles_p05_p95"].keys()) == set(FEATURE_NAMES)
    for col, q in bundle["feature_quantiles_p05_p95"].items():
        assert q["p05"] <= q["p95"], f"Invalid quantile ordering for {col}"

    cal = ProbabilityCalibrator.from_dict(bundle["calibrator"])
    cal_preds = cal.predict_proba(raw_preds)
    assert np.all((cal_preds >= 0.0) & (cal_preds <= 1.0))

    # Reload AuditCertificate from disk and verify signature
    reloaded = AuditCertificate.model_validate_json(cert_path.read_text(encoding="utf-8"))
    assert reloaded == cert
    assert verify_certificate_signature(reloaded) is True
