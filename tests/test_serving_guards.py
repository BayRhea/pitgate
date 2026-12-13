"""Tests for PR #5A production serving guards, CORS, MCP host handling, and canonical SHA-256 parity."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from pitgate.firewall.gate import sign_audit_certificate, verify_certificate_signature
from pitgate.serving.modal_app import create_app
from specs.contracts import AuditCertificate, FirewallMetrics

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rate_limiter_enforces_429_and_exempts_healthz_and_options(tmp_path: Path) -> None:
    app = create_app(
        artifact_dir=tmp_path / "missing_artifact",
        rate_limit_per_minute=3,
    )
    with TestClient(app) as client:
        headers = {
            "X-Forwarded-For": "203.0.113.10, 10.0.0.1",
            "Origin": "https://bayrhea.github.io",
        }
        # First 3 requests consume the sliding-window budget (fail-closed 503 without artifact)
        for _ in range(3):
            resp = client.get("/v1/certificate", headers=headers)
            assert resp.status_code == 503

        # 4th request from same X-Forwarded-For IP hits 429 with Retry-After + CORS header
        blocked = client.get("/v1/certificate", headers=headers)
        assert blocked.status_code == 429
        assert "retry-after" in blocked.headers
        assert int(blocked.headers["retry-after"]) >= 1
        assert blocked.headers.get("access-control-allow-origin") == "*"

        # /healthz must remain exempt even after IP is rate-limited
        for _ in range(5):
            health = client.get("/healthz", headers=headers)
            assert health.status_code == 200

        # OPTIONS preflight must remain exempt even after IP is rate-limited
        preflight = client.options(
            "/v1/scan",
            headers={
                "X-Forwarded-For": "203.0.113.10, 10.0.0.1",
                "Origin": "https://bayrhea.github.io",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "*"

        # Different client IP in X-Forwarded-For has an independent window
        other_ip = client.get(
            "/v1/certificate",
            headers={"X-Forwarded-For": "203.0.113.99"},
        )
        assert other_ip.status_code == 503


def test_rate_limiter_disabled_when_zero_or_env_zero(tmp_path: Path, monkeypatch) -> None:
    app = create_app(
        artifact_dir=tmp_path / "missing_artifact",
        rate_limit_per_minute=0,
    )
    with TestClient(app) as client:
        for _ in range(10):
            resp = client.get("/v1/certificate")
            assert resp.status_code == 503

    monkeypatch.setenv("PITGATE_RATE_LIMIT_PER_MIN", "0")
    env_app = create_app(artifact_dir=tmp_path / "missing_artifact")
    with TestClient(env_app) as client:
        for _ in range(10):
            resp = client.get("/v1/certificate")
            assert resp.status_code == 503


def test_cors_wildcard_and_modal_host_mcp_access(tmp_path: Path) -> None:
    app = create_app(
        artifact_dir=tmp_path / "missing_artifact",
        rate_limit_per_minute=0,
    )
    with TestClient(app) as client:
        resp = client.get(
            "/healthz",
            headers={"Origin": "https://bayrhea.github.io"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "*"

        # Verify POST /mcp from a *.modal.run host is not blocked by DNS rebinding protection
        mcp_resp = client.post(
            "/mcp",
            headers={
                "Host": "pitgate-serving--modal-asgi-app.modal.run",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {},
            },
        )
        assert mcp_resp.status_code == 200
        body = mcp_resp.json()
        tool_names = {t["name"] for t in body["result"]["tools"]}
        assert "pitgate_get_certificate" in tool_names
        assert "pitgate_scan" in tool_names


def test_sample_dataset_certificate_and_dot_zero_float_signature_verification() -> None:
    sample_ts = (REPO_ROOT / "frontend" / "src" / "data" / "sampleDataset.ts").read_text(
        encoding="utf-8"
    )
    match = re.search(
        r"export const APPROVED_CERTIFICATE_RAW_JSON = `(\{[\s\S]*?\})`;",
        sample_ts,
    )
    assert match is not None, "APPROVED_CERTIFICATE_RAW_JSON not found in sampleDataset.ts"

    raw_json = match.group(1)
    assert '"dsr": 1.0' in raw_json

    cert = AuditCertificate.model_validate(json.loads(raw_json))
    assert verify_certificate_signature(cert) is True

    # Tampering a single metric digit must fail canonical signature verification
    tampered_raw = raw_json.replace('"pbo": 0.067', '"pbo": 0.068')
    tampered_cert = AuditCertificate.model_validate(json.loads(tampered_raw))
    assert verify_certificate_signature(tampered_cert) is False

    # Explicit Python-generated certificate containing multiple .0 float values
    dot_zero_cert = sign_audit_certificate(
        status="REJECTED",
        model_id="dot-zero-canonical-test-v0.1",
        feature_schema_sha256="a" * 64,
        policy_sha256="b" * 64,
        artifact_sha256="c" * 64,
        metrics=FirewallMetrics(
            pbo=0.0,
            dsr=1.0,
            bss=0.0,
            ece=0.0,
            spiegelhalter_z=0.0,
            purge_ratio=0.0,
            avg_uniqueness=1.0,
            holdout_sharpe=0.0,
            holdout_auc=0.5,
        ),
        reasons=["test_dot_zero"],
        issued_at_utc=datetime(2026, 12, 13, 6, 0, 0, tzinfo=timezone.utc),
    )
    assert verify_certificate_signature(dot_zero_cert) is True
