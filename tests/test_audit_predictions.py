"""Tests for strategy-agnostic predictions auditor, CLI, and POST /v1/audit-predictions."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from pitgate.cli import EXIT_APPROVED, EXIT_ERROR, EXIT_REJECTED, run_cli
from pitgate.firewall.gate import verify_certificate_signature
from pitgate.firewall.predictions_audit import (
    MIN_PREDICTION_SAMPLES,
    audit_predictions,
    serialize_certificate_json,
)
from pitgate.serving.modal_app import create_app
from specs.contracts import MAX_API_PREDICTION_RECORDS, AuditCertificate


def _make_clean_predictions_df(
    n_steps: int = 240,
    symbols: tuple[str, ...] = ("BTC", "ETH"),
    horizon_hours: int = 4,
    step_hours: int = 4,
    edge_strength: float = 0.012,
    seed: int = 101,
    use_gross: bool = False,
) -> pd.DataFrame:
    """Generate a deterministic, well-calibrated, positive-edge prediction DataFrame."""
    rng = np.random.default_rng(seed)
    base_times = pd.date_range(
        "2025-01-01T00:00:00Z", periods=n_steps, freq=f"{step_hours}h", tz="UTC"
    )
    rows: list[dict[str, object]] = []
    for sym in symbols:
        # Calibrated probabilities spanning [0.15, 0.85]
        probs = rng.choice([0.15, 0.25, 0.35, 0.65, 0.75, 0.85], size=n_steps)
        # Draw y_true with exact per-bin empirical frequencies matching probs
        y_true = np.zeros(n_steps, dtype=np.int32)
        for p_val in np.unique(probs):
            idx = np.flatnonzero(probs == p_val)
            k_pos = int(round(float(p_val) * len(idx)))
            chosen = rng.choice(idx, size=k_pos, replace=False)
            y_true[chosen] = 1

        # Returns aligned with y_true so p >= 0.50 earns consistent positive Sharpe
        noise = rng.normal(0.0, 0.0025, size=n_steps)
        net_ret = np.where(y_true == 1, edge_strength, -edge_strength * 0.85) + noise

        for i in range(n_steps):
            dt = base_times[i]
            et = dt + pd.Timedelta(hours=horizon_hours)
            rec: dict[str, object] = {
                "symbol": sym,
                "decision_time": dt.isoformat(),
                "exit_time": et.isoformat(),
                "predicted_prob": float(probs[i]),
                "y_true": int(y_true[i]),
            }
            if use_gross:
                rec["gross_return"] = float(net_ret[i] + 0.0015)
            else:
                rec["net_return"] = float(net_ret[i])
            rows.append(rec)

    return pd.DataFrame(rows)


def _canonical_sha256_webcrypto_equivalent(raw_json_text: str) -> str:
    """Replicate frontend/src/utils/canonicalSha256.ts hashing over parsed JSON."""
    parsed = json.loads(raw_json_text)
    parsed.pop("certificate_sha256", None)
    canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_clean_predictions_approved_and_canonical_signature() -> None:
    df = _make_clean_predictions_df(n_steps=240, symbols=("BTC", "ETH"))
    cert = audit_predictions(df, model_id="clean-alpha-v1", n_trials=1)

    assert cert.status == "APPROVED", f"Unexpected rejection reasons: {cert.reasons}"
    assert cert.reasons == []
    assert verify_certificate_signature(cert)

    raw_json = serialize_certificate_json(cert)
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    assert _canonical_sha256_webcrypto_equivalent(raw_json) == cert.certificate_sha256

    # Non-overlapping 4h labels on 4h grid -> avg_uniqueness == 1.0
    assert cert.metrics.avg_uniqueness == pytest.approx(1.0, abs=1e-4)
    assert cert.metrics.n_effective_holdout == pytest.approx(float(len(df)), abs=1e-3)
    assert cert.metrics.ece_ci_95 is not None
    assert cert.metrics.sharpe_se is not None and cert.metrics.sharpe_se > 0.0


def test_overlapping_intervals_reduce_uniqueness_and_n_effective() -> None:
    # 12h horizon on 4h step -> 3x overlapping intervals per symbol
    df_overlap = _make_clean_predictions_df(
        n_steps=180, symbols=("BTC", "ETH"), horizon_hours=12, step_hours=4
    )
    cert = audit_predictions(df_overlap, model_id="overlap-model")

    assert verify_certificate_signature(cert)
    assert cert.metrics.avg_uniqueness < 0.45
    assert cert.metrics.n_effective_holdout is not None
    assert cert.metrics.n_effective_holdout < len(df_overlap) * 0.45
    assert cert.metrics.purge_ratio > 0.0


def test_cost_bps_applied_to_gross_return_and_not_double_deducted_on_net() -> None:
    df_net = _make_clean_predictions_df(n_steps=180, symbols=("BTC",), use_gross=False)
    cert_net_0 = audit_predictions(df_net, cost_bps=0.0)
    cert_net_50 = audit_predictions(df_net, cost_bps=50.0)
    assert cert_net_0.metrics.holdout_sharpe == pytest.approx(
        cert_net_50.metrics.holdout_sharpe, abs=1e-6
    )

    df_gross = _make_clean_predictions_df(n_steps=180, symbols=("BTC",), use_gross=True)
    cert_gross_low = audit_predictions(df_gross, cost_bps=15.0)
    cert_gross_high = audit_predictions(df_gross, cost_bps=200.0)
    assert cert_gross_low.metrics.holdout_sharpe > cert_gross_high.metrics.holdout_sharpe


@pytest.mark.parametrize(
    ("mutator", "expected_reason_prefix"),
    [
        (
            lambda d: d.assign(exit_time=d["decision_time"]),
            "decision_time_not_before_exit_time",
        ),
        (
            lambda d: d.assign(
                decision_time=d["decision_time"].str.replace("+00:00", "", regex=False)
            ),
            "timestamp_not_timezone_aware:decision_time",
        ),
        (
            lambda d: pd.concat([d, d.iloc[[0]]], ignore_index=True),
            "duplicate_symbol_decision_time",
        ),
        (
            lambda d: d.assign(predicted_prob=np.where(d.index == 0, 1.25, d["predicted_prob"])),
            "invalid_predicted_prob",
        ),
        (
            lambda d: d.assign(y_true=np.where(d.index == 0, 2, d["y_true"])),
            "invalid_y_true",
        ),
        (
            lambda d: d.iloc[: MIN_PREDICTION_SAMPLES - 1].copy(),
            "insufficient_samples:",
        ),
    ],
)
def test_integrity_and_pit_violations_fail_closed_rejected(
    mutator, expected_reason_prefix: str
) -> None:
    df = _make_clean_predictions_df(n_steps=80, symbols=("BTC",))
    bad_df = mutator(df)
    cert = audit_predictions(bad_df, model_id="corrupted-model")

    assert cert.status == "REJECTED"
    assert any(r.startswith(expected_reason_prefix) for r in cert.reasons), cert.reasons
    assert verify_certificate_signature(cert)
    raw_json = serialize_certificate_json(cert)
    assert _canonical_sha256_webcrypto_equivalent(raw_json) == cert.certificate_sha256


def test_high_n_trials_penalizes_dsr_and_rejects() -> None:
    # Weak-to-moderate positive edge that passes DSR at n_trials=1 but fails under heavy data snooping
    df = _make_clean_predictions_df(
        n_steps=160, symbols=("BTC",), edge_strength=0.0022, seed=77
    )
    cert_1 = audit_predictions(df, model_id="modest-edge", n_trials=1)
    cert_many = audit_predictions(df, model_id="modest-edge", n_trials=50_000)

    assert cert_many.metrics.dsr < cert_1.metrics.dsr
    assert cert_many.status == "REJECTED"
    assert any(r.startswith("dsr_below_min:") for r in cert_many.reasons)


def test_noisy_and_regime_breaking_predictions_rejected() -> None:
    rng = np.random.default_rng(2026)
    n_steps = 200
    times = pd.date_range("2025-01-01T00:00:00Z", periods=n_steps, freq="4h", tz="UTC")
    # Overconfident miscalibrated random noise
    noisy_df = pd.DataFrame(
        {
            "symbol": ["BTC"] * n_steps,
            "as_of_time": [t.isoformat() for t in times],
            "horizon": ["4h"] * n_steps,
            "predicted_prob": rng.uniform(0.05, 0.95, size=n_steps),
            "y_true": rng.integers(0, 2, size=n_steps),
            "net_return": rng.normal(-0.0005, 0.01, size=n_steps),
        }
    )
    cert_noisy = audit_predictions(noisy_df, model_id="noisy-agent")
    assert cert_noisy.status == "REJECTED"
    assert len(cert_noisy.reasons) >= 1
    assert verify_certificate_signature(cert_noisy)

    # Regime-breaking series: strong first half, sharp breakdown in second half
    half = n_steps // 2
    probs = np.concatenate([np.full(half, 0.75), np.full(half, 0.75)])
    y_true = np.concatenate([np.ones(half, dtype=int), np.zeros(half, dtype=int)])
    net_ret = np.concatenate([np.full(half, 0.01), np.full(half, -0.012)]) + rng.normal(
        0.0, 0.001, size=n_steps
    )
    regime_df = pd.DataFrame(
        {
            "symbol": ["ETH"] * n_steps,
            "decision_time": [t.isoformat() for t in times],
            "exit_time": [(t + pd.Timedelta(hours=4)).isoformat() for t in times],
            "predicted_prob": probs,
            "y_true": y_true,
            "net_return": net_ret,
        }
    )
    cert_regime = audit_predictions(regime_df, model_id="regime-overfit")
    assert cert_regime.status == "REJECTED"
    assert cert_regime.metrics.pbo >= 0.4


def test_cli_exit_codes_function_and_installed_binary(tmp_path: Path) -> None:
    clean_df = _make_clean_predictions_df(n_steps=200, symbols=("BTC", "ETH"))
    parquet_path = tmp_path / "clean.parquet"
    clean_df.to_parquet(parquet_path, index=False)
    out_cert = tmp_path / "clean_cert.json"

    # 1. In-process run_cli -> 0 (APPROVED)
    code_ok = run_cli(
        [
            "audit-predictions",
            "--input",
            str(parquet_path),
            "--output",
            str(out_cert),
            "--n-trials",
            "1",
        ]
    )
    assert code_ok == EXIT_APPROVED
    assert out_cert.is_file()
    loaded = AuditCertificate.model_validate_json(out_cert.read_text(encoding="utf-8"))
    assert loaded.status == "APPROVED"
    assert verify_certificate_signature(loaded)

    # 2. Real installed `.venv/bin/pitgate` binary -> 2 (REJECTED) on leaked CSV
    leaked_df = clean_df.assign(exit_time=clean_df["decision_time"])
    csv_path = tmp_path / "leaked.csv"
    leaked_df.to_csv(csv_path, index=False)

    pitgate_bin = Path(sys.executable).parent / "pitgate"
    assert pitgate_bin.is_file(), f"Expected installed CLI binary at {pitgate_bin}"

    proc_rej = subprocess.run(
        [str(pitgate_bin), "audit-predictions", "--input", str(csv_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_rej.returncode == EXIT_REJECTED
    rej_cert = AuditCertificate.model_validate_json(proc_rej.stdout.strip())
    assert rej_cert.status == "REJECTED"
    assert verify_certificate_signature(rej_cert)

    # 3. Missing column / invalid schema -> 1 (ERROR)
    bad_csv = tmp_path / "missing_cols.csv"
    pd.DataFrame({"symbol": ["BTC"], "predicted_prob": [0.6]}).to_csv(bad_csv, index=False)
    proc_err = subprocess.run(
        [str(pitgate_bin), "audit-predictions", "--input", str(bad_csv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_err.returncode == EXIT_ERROR


def test_rest_audit_predictions_endpoint_signature_limits_and_rate_limit(
    tmp_path: Path,
) -> None:
    # Works standalone even when no artifact directory exists
    app = create_app(artifact_dir=tmp_path / "nonexistent", rate_limit_per_minute=2)
    df = _make_clean_predictions_df(n_steps=160, symbols=("BTC", "ETH"))
    records = df.to_dict(orient="records")

    with TestClient(app) as client:
        # 1. Clean APPROVED request
        resp_ok = client.post(
            "/v1/audit-predictions",
            json={"records": records, "model_id": "rest-clean", "n_trials": 1},
        )
        assert resp_ok.status_code == 200
        cert_ok = AuditCertificate.model_validate(resp_ok.json())
        assert cert_ok.status == "APPROVED"
        assert verify_certificate_signature(cert_ok)
        assert _canonical_sha256_webcrypto_equivalent(resp_ok.text) == cert_ok.certificate_sha256

        # 2. Integrity-violating REJECTED request (sharpe_se omitted cleanly in JSON)
        bad_records = records[:10]
        resp_rej = client.post(
            "/v1/audit-predictions",
            json={"records": bad_records, "model_id": "rest-short"},
        )
        assert resp_rej.status_code == 200
        cert_rej = AuditCertificate.model_validate(resp_rej.json())
        assert cert_rej.status == "REJECTED"
        assert verify_certificate_signature(cert_rej)
        assert _canonical_sha256_webcrypto_equivalent(resp_rej.text) == cert_rej.certificate_sha256

        # 3. Rate-limit guard (3rd request within 60s -> HTTP 429)
        resp_429 = client.post(
            "/v1/audit-predictions",
            json={"records": bad_records, "model_id": "rest-rate-limited"},
        )
        assert resp_429.status_code == 429

    # 4. Max record limit (> 10,000 records -> HTTP 422)
    app_no_rl = create_app(artifact_dir=tmp_path / "nonexistent", rate_limit_per_minute=0)
    one_rec = records[0]
    with TestClient(app_no_rl) as client:
        resp_too_many = client.post(
            "/v1/audit-predictions",
            json={"records": [one_rec] * (MAX_API_PREDICTION_RECORDS + 1)},
        )
        assert resp_too_many.status_code == 422
