"""Regression tests for Task 11 / v0.2.1 pre-freeze hardening and MCP Registry readiness."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.stats import kurtosis, norm, skew

from pitgate.attestation.eas import (
    ZERO_ADDRESS,
    PitGateAttestationPayload,
    decode_pitgate_attestation_data,
    encode_pitgate_attestation_data,
)
from pitgate.firewall.gate import _canonical_json
from pitgate.firewall.metrics import EULER_MASCHERONI, compute_dsr
from pitgate.firewall.predictions_audit import (
    MAX_PREDICTION_COLUMNS,
    MAX_PREDICTION_TRIALS,
    PredictionSchemaError,
    audit_predictions,
    compute_predictions_audit_advisories,
)
from pitgate.serving.modal_app import (
    MAX_AUDIT_PREDICTIONS_BODY_BYTES,
    create_app,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dsr_matches_independent_per_bar_raw_pearson_kurtosis_reference() -> None:
    """Verify compute_dsr uses per-bar Sharpe and raw Pearson kurtosis (normal=3.0)."""
    rng = np.random.default_rng(2026)
    returns = rng.normal(loc=0.0025, scale=0.015, size=250)

    # Independent closed-form Bailey & Lopez de Prado (2014) reference
    t_len = len(returns)
    sr_bar = float(np.mean(returns) / np.std(returns, ddof=1))
    g3 = float(skew(returns, bias=False))
    raw_kurt = float(kurtosis(returns, fisher=False, bias=False))
    assert 2.0 < raw_kurt < 4.5  # Raw Pearson kurtosis centers near 3.0 for Gaussian

    sigma_sr = math.sqrt(
        (1.0 - g3 * sr_bar + ((raw_kurt - 1.0) / 4.0) * (sr_bar**2)) / float(t_len - 1)
    )
    expected_psr = float(norm.cdf(sr_bar / sigma_sr))
    assert compute_dsr(returns, n_trials=1) == pytest.approx(expected_psr, abs=1e-12)

    # Multiple-testing DSR reference (n_trials=25, sr_variance=0.04)
    n_trials = 25
    sr_var = 0.04
    z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    sr_0 = math.sqrt(sr_var) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)
    expected_dsr = float(norm.cdf((sr_bar - sr_0) / sigma_sr))
    assert compute_dsr(returns, n_trials=n_trials, sr_variance=sr_var) == pytest.approx(
        expected_dsr, abs=1e-12
    )

    # Fat-tailed series with identical per-bar mean/std must have lower DSR than Gaussian
    # due to larger raw Pearson kurtosis penalty ((kappa - 1) / 4) * sr_bar^2.
    base = np.full(200, 0.01, dtype=np.float64)
    base[::2] = -0.005
    heavy = base.copy()
    heavy[0] = 0.09
    heavy[1] = -0.085
    # Normalize both to identical positive per-bar Sharpe = 0.20
    base_norm = (base - np.mean(base)) / np.std(base, ddof=1) + 0.20
    heavy_norm = (heavy - np.mean(heavy)) / np.std(heavy, ddof=1) + 0.20
    assert float(kurtosis(heavy_norm, fisher=False, bias=False)) > float(
        kurtosis(base_norm, fisher=False, bias=False)
    )
    assert compute_dsr(heavy_norm, n_trials=1) < compute_dsr(base_norm, n_trials=1)


def test_canonical_json_rejects_nan_and_infinity_fail_closed() -> None:
    """_canonical_json must enforce allow_nan=False."""
    with pytest.raises(ValueError):
        _canonical_json({"metric": float("nan")})
    with pytest.raises(ValueError):
        _canonical_json({"metric": float("inf")})
    with pytest.raises(ValueError):
        _canonical_json({"metric": float("-inf")})
    assert _canonical_json({"b": 1, "a": 2.5}) == '{"a":2.5,"b":1}'


def test_predictions_audit_advisories_and_schema_limits() -> None:
    """Verify self-reported n_trials disclaimer, K_eff warning, and column/trial caps."""
    rng = np.random.default_rng(7)
    base_time = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    common = rng.normal(0.0, 0.02, size=60)

    rows: list[dict[str, object]] = []
    for sym in ("BTC", "ETH", "SOL"):
        noise = rng.normal(0.0, 0.003, size=60)
        rets = common + noise
        for i in range(60):
            dec = base_time + timedelta(hours=4 * i)
            ext = dec + timedelta(hours=4)
            rows.append(
                {
                    "symbol": sym,
                    "decision_time": dec.isoformat(),
                    "exit_time": ext.isoformat(),
                    "predicted_prob": 0.6 if rets[i] > 0 else 0.4,
                    "y_true": 1 if rets[i] > 0 else 0,
                    "net_return": float(rets[i]),
                }
            )

    advisories = compute_predictions_audit_advisories(rows, n_trials=12)
    assert "self-reported" in str(advisories["self_reported_n_trials_disclaimer"]).lower()
    assert advisories["n_trials_reported"] == 12
    assert advisories["n_symbols"] == 3
    assert advisories["rho_mean"] is not None and float(advisories["rho_mean"]) > 0.70
    assert float(advisories["k_effective"]) < 1.5
    assert advisories["cross_sectional_correlation_warning"] is not None

    # Excessive n_trials rejected fail-closed
    with pytest.raises(PredictionSchemaError, match="n_trials"):
        audit_predictions(rows, n_trials=MAX_PREDICTION_TRIALS + 1)

    # Excessive columns rejected fail-closed
    wide_df = pd.DataFrame(rows)
    for col_idx in range(MAX_PREDICTION_COLUMNS):
        wide_df[f"extra_col_{col_idx}"] = 0.0
    with pytest.raises(PredictionSchemaError, match="Too many columns"):
        audit_predictions(wide_df)


def test_modal_audit_predictions_1mb_body_limit_and_proxy_rate_limiter(tmp_path: Path) -> None:
    """Enforce 1 MiB HTTP 413 before JSON parsing and rightmost X-Forwarded-For rate limiting."""
    app = create_app(
        artifact_dir=tmp_path / "missing_artifact",
        rate_limit_per_minute=3,
    )
    with TestClient(app) as client:
        # 1. Oversized raw payload (> 1 MiB) must return HTTP 413 before JSON/Pydantic parsing
        oversized = b"{" + (b"x" * (MAX_AUDIT_PREDICTIONS_BODY_BYTES + 64))
        resp_413 = client.post(
            "/v1/audit-predictions",
            content=oversized,
            headers={
                "Content-Type": "application/json",
                "X-Forwarded-For": "198.51.100.1",
            },
        )
        assert resp_413.status_code == 413

        # 2. Rotating spoofed leftmost X-Forwarded-For cannot bypass the rightmost proxy IP bucket
        for i in range(3):
            r = client.get(
                "/v1/certificate",
                headers={"X-Forwarded-For": f"1.1.1.{i + 1}, 198.51.100.77"},
            )
            assert r.status_code == 503

        blocked = client.get(
            "/v1/certificate",
            headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.77"},
        )
        assert blocked.status_code == 429

        # 3. CORS allow_credentials remains False
        cors_resp = client.get(
            "/healthz",
            headers={"Origin": "https://bayrhea.github.io"},
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-credentials") is None


def test_eas_hardening_utf8_empty_string_and_trust_boundary() -> None:
    """Verify EAS Word-1 strict check, UTF-8/empty string ABI parity, and Schema #2891 trust boundary."""
    # Python ABI round-trip with multi-byte UTF-8 characters (UTF-8 byte length != char count)
    edge_payload = PitGateAttestationPayload(
        certificate_sha256="0x" + "ab" * 32,
        model_id="utf8-model-şğüöç",
        audit_status="REJECTED",
        dataset_sha256="cd" * 32,
        audited_at_unix=1797150091,
        policy_version="v0.2:café-🚀",
    )
    encoded = encode_pitgate_attestation_data(edge_payload)
    decoded = decode_pitgate_attestation_data(encoded)
    assert decoded == edge_payload

    # Empty model_id fails closed in PitGateAttestationPayload validation
    with pytest.raises(ValueError, match="model_id"):
        PitGateAttestationPayload(
            certificate_sha256="0x" + "ab" * 32,
            model_id="",
            audit_status="REJECTED",
            dataset_sha256="cd" * 32,
            audited_at_unix=1797150091,
            policy_version="v0.2:test",
        )

    # Frontend TS static checks (strict Word-1 match + TextEncoder + empty string guard)
    ts_calldata = (REPO_ROOT / "frontend" / "src" / "utils" / "easCalldata.ts").read_text(
        encoding="utf-8"
    )
    assert "export function isSchemaRegisteredOnChain" in ts_calldata
    assert "word1 === expectedNorm" in ts_calldata
    assert "if (raw.length === 0)" in ts_calldata
    assert "new TextEncoder()" in ts_calldata

    ts_panel = (
        REPO_ROOT / "frontend" / "src" / "components" / "EasAttestationPanel.tsx"
    ).read_text(encoding="utf-8")
    assert "isSchemaRegisteredOnChain(" in ts_panel
    assert "parseGetSchemaResultUid" not in ts_panel
    assert "Trust Boundary" in ts_panel

    # Confirmed on-chain JSON trust boundary metadata
    record = json.loads(
        (REPO_ROOT / "attestations" / "base_sepolia_real_market_4h.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["schemaIndex"] == 2891
    assert "MetaMask: Gas Station 3" in record["schemaCreatorNote"]
    assert "0xB42F" in record["schemaCreatorNote"]
    assert record["resolver"] == ZERO_ADDRESS
    assert record["revocable"] is True


def test_official_mcp_registry_and_doc_hardening() -> None:
    """Verify README MCP comment, server.json description <= 100 chars, and audit doc notes."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "<!-- mcp-name: io.github.BayRhea/pitgate -->" in readme
    assert "MetaMask: Gas Station 3" in readme
    assert "multi-model adversarial CI" in readme

    server_meta = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert server_meta["name"] == "io.github.BayRhea/pitgate"
    assert len(server_meta["description"]) <= 100

    real_market_doc = (REPO_ROOT / "REAL_MARKET_AUDIT.md").read_text(encoding="utf-8")
    assert "K_eff" in real_market_doc

    ab_doc = (REPO_ROOT / "TRADING_AGENTS_AB.md").read_text(encoding="utf-8")
    assert "synthetic upper-bound" in ab_doc.lower()
