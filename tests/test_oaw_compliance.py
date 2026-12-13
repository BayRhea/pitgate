"""Compliance tests for PitGate Open Agentic Web (OAW / Doorframe) manifests, runtime, bridge, and discovery endpoints."""

from __future__ import annotations

import ast
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from fastapi.testclient import TestClient

from bridge.oaw_bridge import (
    CertificateVerificationError,
    PitGateOAWBridge,
    RateLimitError,
)
from pitgate.serving.modal_app import create_app
from runtime.agent_runtime import (
    ALLOWED_MCP_TOOLS,
    PitGateAgentRuntime,
    compute_certificate_sha256,
)
from specs.contracts import AuditCertificate, FirewallMetrics

EXPECTED_VERSION = "0.2.0"
EXPECTED_MODAL_BASE_URL = (
    "https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run"
)
EXPECTED_MCP_URL = f"{EXPECTED_MODAL_BASE_URL}/mcp"
EXPECTED_PAGES_URL = "https://bayrhea.github.io/pitgate/"

DISCOVERY_ENDPOINTS = (
    "/.well-known/agent-manifest.json",
    "/.well-known/agent-card.json",
    "/.well-known/mcp.json",
    "/agent-manifest.json",
    "/agent-mcp.json",
    "/pitgate.network.json",
)

SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
)

FORBIDDEN_RUNTIME_IMPORTS = {
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "langchain_core",
    "llama_index",
    "cohere",
    "mistralai",
    "groq",
    "together",
    "replicate",
    "vertexai",
    "vllm",
    "ollama",
    "transformers",
    "dspy",
    "pydantic_ai",
    "crewai",
    "autogen",
    "pickle",
    "joblib",
}


def _make_sample_audit_payload(n_rows: int = 120) -> dict[str, Any]:
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    records = []
    for i in range(n_rows):
        ts = (start + timedelta(hours=4 * i)).isoformat()
        exit_ts = (start + timedelta(hours=4 * (i + 1))).isoformat()
        y_true = 1 if i % 2 == 0 else 0
        prob = 0.72 if y_true == 1 else 0.28
        realized = 0.008 if y_true == 1 else -0.006
        records.append(
            {
                "symbol": "BTC-PERP",
                "decision_time": ts,
                "exit_time": exit_ts,
                "predicted_prob": prob,
                "y_true": y_true,
                "net_return": realized,
            }
        )
    return {
        "model_id": "oaw-test-strategy",
        "n_trials": 5,
        "cost_bps": 5.0,
        "decision_threshold": 0.5,
        "records": records,
    }


def _make_signed_approved_certificate() -> dict[str, Any]:
    now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    base = AuditCertificate(
        certificate_version="1.0",
        status="APPROVED",
        model_id="oaw-approved-test",
        feature_schema_sha256="a" * 64,
        policy_sha256="b" * 64,
        artifact_sha256="c" * 64,
        metrics=FirewallMetrics(
            pbo=0.12,
            dsr=0.92,
            bss=0.18,
            ece=0.03,
            spiegelhalter_z=0.5,
            purge_ratio=0.05,
            avg_uniqueness=0.85,
            holdout_sharpe=1.45,
            holdout_auc=0.71,
            n_effective_holdout=120.0,
        ),
        reasons=[],
        issued_at_utc=now,
        certificate_sha256="0" * 64,
    )
    digest = compute_certificate_sha256(base)
    signed = base.model_copy(update={"certificate_sha256": digest})
    return signed.model_dump(mode="json")


def test_manifests_schema_version_urls_and_parity() -> None:
    server_json = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert server_json["version"] == EXPECTED_VERSION
    assert server_json["websiteUrl"] == EXPECTED_PAGES_URL
    assert server_json["remotes"][0]["url"] == EXPECTED_MCP_URL

    network = json.loads((REPO_ROOT / "pitgate.network.json").read_text(encoding="utf-8"))
    agent_manifest = json.loads((REPO_ROOT / "agent-manifest.json").read_text(encoding="utf-8"))
    agent_mcp = json.loads((REPO_ROOT / "agent-mcp.json").read_text(encoding="utf-8"))
    agent_card = json.loads(
        (REPO_ROOT / ".well-known" / "agent-card.json").read_text(encoding="utf-8")
    )

    for doc in (network, agent_manifest, agent_mcp, agent_card):
        assert doc["version"] == EXPECTED_VERSION

    assert network["homepage"] == EXPECTED_PAGES_URL
    assert network["endpoints"]["api_base_url"] == EXPECTED_MODAL_BASE_URL
    assert network["endpoints"]["mcp_url"] == EXPECTED_MCP_URL
    assert network["runtime"]["server_llm_cost_usd"] == 0.0
    assert network["runtime"]["llm_required"] is False
    assert set(network["capabilities"]["read_only_mcp_tools"]) == set(ALLOWED_MCP_TOOLS)

    assert agent_manifest["website_url"] == EXPECTED_PAGES_URL
    assert agent_manifest["api_base_url"] == EXPECTED_MODAL_BASE_URL
    assert agent_manifest["mcp_url"] == EXPECTED_MCP_URL
    assert agent_manifest["pricing"]["server_llm_cost_usd"] == 0.0
    assert [t["name"] for t in agent_manifest["interfaces"]["mcp"]["tools"]] == list(
        ALLOWED_MCP_TOOLS
    )

    assert agent_mcp["website_url"] == EXPECTED_PAGES_URL
    assert agent_mcp["transport"]["url"] == EXPECTED_MCP_URL
    assert agent_mcp["authentication"]["server_llm_cost_usd"] == 0.0
    assert [t["name"] for t in agent_mcp["tools"]] == list(ALLOWED_MCP_TOOLS)

    assert agent_card["url"] == EXPECTED_MODAL_BASE_URL
    assert agent_card["documentationUrl"] == EXPECTED_PAGES_URL
    assert agent_card["endpoints"]["mcp"] == EXPECTED_MCP_URL
    assert agent_card["capabilities"]["zeroServerLlm"] is True

    # Byte-for-byte parity across root, .well-known/, and frontend/public/.well-known/
    assert (REPO_ROOT / "agent-manifest.json").read_bytes() == (
        REPO_ROOT / ".well-known" / "agent-manifest.json"
    ).read_bytes()
    assert (REPO_ROOT / "agent-mcp.json").read_bytes() == (
        REPO_ROOT / ".well-known" / "mcp.json"
    ).read_bytes()

    for filename in ("agent-card.json", "agent-manifest.json", "mcp.json"):
        root_bytes = (REPO_ROOT / ".well-known" / filename).read_bytes()
        pages_bytes = (REPO_ROOT / "frontend" / "public" / ".well-known" / filename).read_bytes()
        assert root_bytes == pages_bytes, f".well-known/{filename} drifted from frontend/public/"

    assert (REPO_ROOT / "frontend" / "public" / ".nojekyll").exists()


def test_zero_secrets_and_zero_llm_pickle_imports_in_oaw_assets() -> None:
    files_to_scan = [
        REPO_ROOT / "pitgate.network.json",
        REPO_ROOT / "agent-manifest.json",
        REPO_ROOT / "agent-mcp.json",
        REPO_ROOT / ".well-known" / "agent-card.json",
        REPO_ROOT / ".well-known" / "agent-manifest.json",
        REPO_ROOT / ".well-known" / "mcp.json",
        *sorted((REPO_ROOT / "runtime").rglob("*.py")),
        *sorted((REPO_ROOT / "bridge").rglob("*.py")),
    ]
    for path in files_to_scan:
        text = path.read_text(encoding="utf-8")
        for pat in SECRET_PATTERNS:
            assert not pat.search(text), f"Potential secret pattern found in {path}"

    for py_dir in (REPO_ROOT / "runtime", REPO_ROOT / "bridge"):
        for py_file in sorted(py_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        assert root_mod not in FORBIDDEN_RUNTIME_IMPORTS
                        assert alias.name not in FORBIDDEN_RUNTIME_IMPORTS
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    root_mod = mod.split(".")[0] if mod else ""
                    assert root_mod not in FORBIDDEN_RUNTIME_IMPORTS
                    assert mod not in FORBIDDEN_RUNTIME_IMPORTS


def test_runtime_cold_start_deterministic_and_fail_closed(tmp_path: Path) -> None:
    rt = PitGateAgentRuntime(artifact_dir=tmp_path / "nonexistent_artifact")
    health = rt.health()
    assert health["status"] == "degraded"
    assert health["model_loaded"] is False
    assert health["server_llm_cost_usd"] == 0.0
    assert health["deterministic"] is True

    schema = rt.dispatch_mcp_tool("pitgate_get_schema")
    assert schema["feature_count"] == 24
    assert schema["model_loaded"] is False
    assert len(schema["feature_schema_sha256"]) == 64

    with pytest.raises(RuntimeError, match="fail-closed"):
        rt.dispatch_mcp_tool("pitgate_get_certificate")

    with pytest.raises(ValueError, match="Unsupported MCP tool"):
        rt.dispatch_mcp_tool("pitgate_nonexistent_tool")

    payload = _make_sample_audit_payload()
    cert_a = rt.audit_predictions(payload)
    cert_b = rt.audit_predictions(payload)
    assert cert_a["status"] == cert_b["status"]
    assert cert_a["metrics"] == cert_b["metrics"]
    assert cert_a["reasons"] == cert_b["reasons"]
    assert cert_a["artifact_sha256"] == cert_b["artifact_sha256"]
    assert cert_a["policy_sha256"] == cert_b["policy_sha256"]
    assert cert_a["certificate_sha256"] == compute_certificate_sha256(
        AuditCertificate.model_validate(cert_a)
    )
    assert cert_a["status"] in {"APPROVED", "REJECTED"}


def test_bridge_fail_closed_certificate_verification_and_rate_limit(tmp_path: Path) -> None:
    signed_cert = _make_signed_approved_certificate()
    verified = PitGateOAWBridge.verify_certificate(
        signed_cert,
        expected_sha256=signed_cert["certificate_sha256"],
    )
    assert verified["status"] == "APPROVED"

    # Reject non-APPROVED status
    rejected_cert = dict(signed_cert, status="REJECTED")
    with pytest.raises(CertificateVerificationError, match="APPROVED"):
        PitGateOAWBridge.verify_certificate(rejected_cert)

    # Reject tampered certificate_sha256
    tampered_cert = dict(signed_cert, certificate_sha256="f" * 64)
    with pytest.raises(CertificateVerificationError, match="mismatch"):
        PitGateOAWBridge.verify_certificate(tampered_cert)

    # Reject pinned digest mismatch
    with pytest.raises(CertificateVerificationError, match="pinned digest"):
        PitGateOAWBridge.verify_certificate(signed_cert, expected_sha256="1" * 64)

    # In-process runtime bridge: tool routing + rate limit enforcement
    rt = PitGateAgentRuntime(artifact_dir=tmp_path / "missing_artifact")
    bridge = PitGateOAWBridge(runtime=rt, max_requests_per_minute=2)

    schema = bridge.call_mcp_tool("pitgate_get_schema")
    assert schema["feature_count"] == 24

    audit_cert = bridge.audit_predictions(_make_sample_audit_payload())
    assert len(audit_cert["certificate_sha256"]) == 64

    with pytest.raises(RateLimitError):
        bridge.call_mcp_tool("pitgate_get_schema")

    with pytest.raises(ValueError, match="not allowed"):
        bridge.call_mcp_tool("unknown_tool")


def test_fastapi_discovery_endpoints_cors_and_bridge_asgi(tmp_path: Path) -> None:
    app = create_app(
        artifact_dir=tmp_path / "missing_artifact",
        rate_limit_per_minute=0,
    )
    with TestClient(app) as client:
        for path in DISCOVERY_ENDPOINTS:
            resp = client.get(path, headers={"Origin": "https://bayrhea.github.io"})
            assert resp.status_code == 200, f"{path} returned {resp.status_code}"
            assert resp.headers["content-type"].startswith("application/json")
            assert resp.headers.get("access-control-allow-origin") == "*"
            body = resp.json()
            assert body["version"] == EXPECTED_VERSION

        # In-process ASGI transport via TestClient (zero outbound network)
        bridge = PitGateOAWBridge(
            base_url=str(client.base_url),
            http_client=client,
            max_requests_per_minute=20,
        )
        manifest = bridge.discover_manifest("/.well-known/agent-manifest.json")
        assert manifest["version"] == EXPECTED_VERSION
        assert manifest["mcp_url"] == EXPECTED_MCP_URL

        schema = bridge.call_mcp_tool("pitgate_get_schema")
        assert schema["feature_count"] == 24

        audit_cert = bridge.audit_predictions(_make_sample_audit_payload())
        assert len(audit_cert["certificate_sha256"]) == 64
