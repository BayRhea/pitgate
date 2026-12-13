"""Tests for Explainable Pre-LLM Funnel, Fail-Closed Loader, FastAPI/MCP Serving,
and Zero-LLM / Zero-Pickle AST Guarantees.
"""

from __future__ import annotations

import ast
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.core.features import ECONOMIC_CLUSTERS, FEATURE_NAMES, FEATURE_SCHEMA_SHA256
from pitgate.core.labeling import generate_planted_edge_dataset
from pitgate.firewall.gate import run_firewall_audit, sign_audit_certificate
from pitgate.funnel.predictor import FunnelPredictor
from pitgate.serving.modal_app import create_app
from specs.contracts import AuditCertificate, ScanRequest, ScanResponse, WhatIfRequest

_BANNED_LLM_MODULES: frozenset[str] = frozenset(
    {
        "openai",
        "anthropic",
        "google.genai",
        "google.generativeai",
        "litellm",
        "langchain",
        "langchain_core",
        "langchain_openai",
        "langchain_anthropic",
        "llama_index",
        "cohere",
        "mistralai",
        "groq",
        "together",
        "vertexai",
        "transformers",
        "vllm",
    }
)

_BANNED_SERIALIZATION_AND_SHAP_MODULES: frozenset[str] = frozenset(
    {
        "pickle",
        "_pickle",
        "cPickle",
        "cloudpickle",
        "dill",
        "joblib",
        "shelve",
        "shap",
    }
)

_MCP_HEADERS: dict[str, str] = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}

_EXPECTED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "pitgate_get_certificate",
        "pitgate_scan",
        "pitgate_what_if",
        "pitgate_get_schema",
    }
)


@pytest.fixture(scope="module")
def approved_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build one Firewall-APPROVED planted-edge bundle shared across this test module."""
    bundle_dir = tmp_path_factory.mktemp("pitgate_approved_bundle")
    raw_df = generate_planted_edge_dataset(
        n_bars_per_symbol=2400,
        symbols=("BTC", "ETH", "SOL"),
        seed=2026,
    )
    audit_result = run_firewall_audit(
        raw_df=raw_df,
        model_id="test-approved-planted-edge",
        output_dir=bundle_dir,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        pt_mult=2.5,
        sl_mult=2.5,
        calibrator_method="beta",
        run_causality_check=True,
    )
    assert audit_result.certificate.status == "APPROVED"

    btc_times = (
        raw_df.loc[raw_df["symbol"] == "BTC", "event_time"]
        .sort_values()
        .reset_index(drop=True)
    )
    cutoff_start = btc_times.iloc[-300]
    serving_df = raw_df.loc[raw_df["event_time"] >= cutoff_start].reset_index(drop=True)
    as_of_time = btc_times.iloc[-1].to_pydatetime()

    predictor = FunnelPredictor.from_artifact_dir(bundle_dir)
    return {
        "artifact_dir": bundle_dir,
        "serving_df": serving_df,
        "as_of_time": as_of_time,
        "predictor": predictor,
        "certificate": audit_result.certificate,
    }


def _copy_bundle(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def test_fail_closed_rejects_rejected_and_tampered_bundles(
    approved_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    src_dir: Path = approved_bundle["artifact_dir"]

    # 1. Missing directory
    with pytest.raises(ValueError, match="Missing audit_certificate.json"):
        FunnelPredictor.from_artifact_dir(tmp_path / "does_not_exist")

    # 2. REJECTED status (even with a valid re-signed certificate_sha256)
    rej_dir = _copy_bundle(src_dir, tmp_path / "rejected_bundle")
    cert_path = rej_dir / "audit_certificate.json"
    orig_cert: AuditCertificate = approved_bundle["certificate"]
    rej_cert = sign_audit_certificate(
        status="REJECTED",
        model_id=orig_cert.model_id,
        feature_schema_sha256=orig_cert.feature_schema_sha256,
        policy_sha256=orig_cert.policy_sha256,
        artifact_sha256=orig_cert.artifact_sha256,
        metrics=orig_cert.metrics,
        reasons=["PBO_EXCEEDED"],
        issued_at_utc=orig_cert.issued_at_utc,
        certificate_version=orig_cert.certificate_version,
    )
    cert_path.write_text(rej_cert.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="REJECTED"):
        FunnelPredictor.from_artifact_dir(rej_dir)

    # 3. Corrupted certificate_sha256
    bad_sig_dir = _copy_bundle(src_dir, tmp_path / "bad_sig_bundle")
    cert_path = bad_sig_dir / "audit_certificate.json"
    cert_data = json.loads(cert_path.read_text(encoding="utf-8"))
    cert_data["certificate_sha256"] = "0" * 64
    cert_path.write_text(json.dumps(cert_data), encoding="utf-8")
    with pytest.raises(ValueError, match="certificate_sha256"):
        FunnelPredictor.from_artifact_dir(bad_sig_dir)

    # 4. Tampered artifact_sha256 (modify model.txt after signing)
    bad_art_dir = _copy_bundle(src_dir, tmp_path / "bad_artifact_bundle")
    model_path = bad_art_dir / "model.txt"
    model_path.write_text(model_path.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_sha256"):
        FunnelPredictor.from_artifact_dir(bad_art_dir)

    # 5. Tampered feature_schema_sha256 (re-signed so signature check passes first)
    bad_schema_dir = _copy_bundle(src_dir, tmp_path / "bad_schema_bundle")
    cert_path = bad_schema_dir / "audit_certificate.json"
    bad_schema_cert = sign_audit_certificate(
        status="APPROVED",
        model_id=orig_cert.model_id,
        feature_schema_sha256="f" * 64,
        policy_sha256=orig_cert.policy_sha256,
        artifact_sha256=orig_cert.artifact_sha256,
        metrics=orig_cert.metrics,
        reasons=[],
        issued_at_utc=orig_cert.issued_at_utc,
        certificate_version=orig_cert.certificate_version,
    )
    cert_path.write_text(bad_schema_cert.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_schema_sha256"):
        FunnelPredictor.from_artifact_dir(bad_schema_dir)


def test_cpp_clustered_shap_additivity_and_no_shap_package(
    approved_bundle: dict[str, Any],
) -> None:
    predictor: FunnelPredictor = approved_bundle["predictor"]
    serving_df: pd.DataFrame = approved_bundle["serving_df"]
    as_of_time = approved_bundle["as_of_time"]

    _, X, _ = predictor._extract_latest_symbol_rows(
        data=serving_df,
        symbols=["BTC", "ETH", "SOL"],
        as_of_time=as_of_time,
    )
    cluster_rows, biases, raw_margins = predictor._compute_cluster_shap_batch(X, atol=1e-5)

    assert len(cluster_rows) == 3
    for idx, cluster_map in enumerate(cluster_rows):
        assert set(cluster_map.keys()) == set(ECONOMIC_CLUSTERS)
        reconstructed_margin = sum(cluster_map.values()) + float(biases[idx])
        assert np.isclose(reconstructed_margin, float(raw_margins[idx]), rtol=0.0, atol=1e-5)

    assert "shap" not in sys.modules


def test_bounded_what_if_clamping_unknown_rejection_and_flip_threshold(
    approved_bundle: dict[str, Any],
) -> None:
    predictor: FunnelPredictor = approved_bundle["predictor"]
    serving_df: pd.DataFrame = approved_bundle["serving_df"]
    as_of_time = approved_bundle["as_of_time"]

    # 1. Unknown feature key rejected
    with pytest.raises(ValueError, match="Unknown feature override"):
        predictor.what_if(
            WhatIfRequest(
                symbol="BTC",
                as_of_time=as_of_time,
                overrides={"nonexistent_alpha_feature": 1.23},
            ),
            data=serving_df,
        )

    # 2. Extreme out-of-range values strictly clamped to [p05, p95]
    f_hi = FEATURE_NAMES[0]
    f_lo = FEATURE_NAMES[1]
    bounds_hi = predictor.feature_quantiles_p05_p95[f_hi]
    bounds_lo = predictor.feature_quantiles_p05_p95[f_lo]

    wi_clamped = predictor.what_if(
        WhatIfRequest(
            symbol="BTC",
            as_of_time=as_of_time,
            overrides={f_hi: 1e6, f_lo: -1e6},
            threshold=0.5,
        ),
        data=serving_df,
        include_flip_thresholds=False,
    )
    assert wi_clamped.was_clamped[f_hi] is True
    assert wi_clamped.was_clamped[f_lo] is True
    assert np.isclose(wi_clamped.clamped_overrides[f_hi], bounds_hi["p95"], rtol=0.0, atol=1e-7)
    assert np.isclose(wi_clamped.clamped_overrides[f_lo], bounds_lo["p05"], rtol=0.0, atol=1e-7)

    # 3. Flip threshold verification: choose threshold at base_score so at least one feature flips
    base_score = wi_clamped.base_score
    probe_threshold = float(np.clip(base_score, 0.05, 0.95))
    wi_flip = predictor.what_if(
        WhatIfRequest(
            symbol="BTC",
            as_of_time=as_of_time,
            overrides={f_hi: bounds_hi["p95"]},
            threshold=probe_threshold,
        ),
        data=serving_df,
        include_flip_thresholds=True,
    )
    assert len(wi_flip.flip_thresholds) > 0
    flip_feat, flip_val = next(iter(wi_flip.flip_thresholds.items()))
    feat_bounds = predictor.feature_quantiles_p05_p95[flip_feat]
    assert feat_bounds["p05"] - 1e-7 <= flip_val <= feat_bounds["p95"] + 1e-7

    # Applying the reported flip threshold must flip passed_funnel
    verify_flip = predictor.what_if(
        WhatIfRequest(
            symbol="BTC",
            as_of_time=as_of_time,
            overrides={flip_feat: flip_val},
            threshold=probe_threshold,
        ),
        data=serving_df,
        include_flip_thresholds=False,
    )
    assert verify_flip.decision_flipped is True


def test_fastapi_rest_and_stateless_streamable_http_mcp(
    approved_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact_dir: Path = approved_bundle["artifact_dir"]
    serving_df: pd.DataFrame = approved_bundle["serving_df"]
    as_of_iso: str = approved_bundle["as_of_time"].isoformat()

    # 1. Cold-start / missing artifact -> fails closed with HTTP 503 (never crashes on app creation)
    cold_app = create_app(artifact_dir=tmp_path / "missing_artifacts", pit_store=serving_df)
    with TestClient(cold_app) as cold_client:
        hz = cold_client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json()["model_loaded"] is False
        assert cold_client.get("/v1/certificate").status_code == 503
        assert (
            cold_client.post(
                "/v1/scan",
                json={"symbols": ["BTC"], "as_of_time": as_of_iso},
            ).status_code
            == 503
        )

    # 2. Full REST + Stateless Streamable HTTP MCP with APPROVED artifact
    app = create_app(artifact_dir=artifact_dir, pit_store=serving_df)
    with TestClient(app) as client:
        # GET /healthz
        r_health = client.get("/healthz")
        assert r_health.status_code == 200
        health_body = r_health.json()
        assert health_body["status"] == "ok"
        assert health_body["model_loaded"] is True
        assert health_body["model_status"] == "APPROVED"

        # GET /v1/certificate
        r_cert = client.get("/v1/certificate")
        assert r_cert.status_code == 200
        cert = AuditCertificate.model_validate(r_cert.json())
        assert cert.status == "APPROVED"
        assert cert.feature_schema_sha256 == FEATURE_SCHEMA_SHA256

        # POST /v1/scan
        r_scan = client.post(
            "/v1/scan",
            json={
                "symbols": ["BTC", "ETH", "SOL"],
                "as_of_time": as_of_iso,
                "threshold": 0.5,
                "include_shap": True,
                "include_what_if": False,
            },
        )
        assert r_scan.status_code == 200
        scan_resp = ScanResponse.model_validate(r_scan.json())
        assert scan_resp.model_status == "APPROVED"
        assert len(scan_resp.results) == 3
        for item in scan_resp.results:
            assert set(item.cluster_shap.keys()) == set(ECONOMIC_CLUSTERS)

        # POST /v1/what-if (valid clamped + invalid unknown feature -> 422)
        r_wi = client.post(
            "/v1/what-if",
            json={
                "symbol": "BTC",
                "as_of_time": as_of_iso,
                "overrides": {FEATURE_NAMES[0]: 9999.0},
                "threshold": 0.5,
            },
        )
        assert r_wi.status_code == 200
        wi_body = r_wi.json()
        assert wi_body["was_clamped"][FEATURE_NAMES[0]] is True

        r_wi_bad = client.post(
            "/v1/what-if",
            json={
                "symbol": "BTC",
                "as_of_time": as_of_iso,
                "overrides": {"bogus_feature": 1.0},
                "threshold": 0.5,
            },
        )
        assert r_wi_bad.status_code == 422

        # Real Streamable HTTP MCP JSON-RPC: initialize
        r_init = client.post(
            "/mcp",
            headers=_MCP_HEADERS,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pitgate-pytest", "version": "0.1.0"},
                },
            },
        )
        assert r_init.status_code == 200
        init_payload = r_init.json()
        assert "result" in init_payload
        assert init_payload["result"]["serverInfo"]["name"] == "pitgate"

        # Real Streamable HTTP MCP JSON-RPC: tools/list
        r_tools = client.post(
            "/mcp",
            headers=_MCP_HEADERS,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
        )
        assert r_tools.status_code == 200
        tools_list = r_tools.json()["result"]["tools"]
        tool_names = {t["name"] for t in tools_list}
        assert tool_names == _EXPECTED_MCP_TOOLS
        for tool_def in tools_list:
            assert tool_def.get("annotations", {}).get("readOnlyHint") is True

        # Real Streamable HTTP MCP JSON-RPC: tools/call (pitgate_get_schema)
        r_call = client.post(
            "/mcp",
            headers=_MCP_HEADERS,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "pitgate_get_schema", "arguments": {}},
            },
        )
        assert r_call.status_code == 200
        assert r_call.json()["result"].get("isError") is not True

        # Verify no /mcp/mcp double-prefix collision
        r_double = client.post(
            "/mcp/mcp",
            headers=_MCP_HEADERS,
            json={"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}},
        )
        assert r_double.status_code == 404


def test_zero_llm_and_zero_pickle_ast_guard() -> None:
    """AST-level enforcement: zero LLM SDKs, zero pickle/joblib, zero Python shap in src/ (and frontend/)."""
    roots = [_REPO_ROOT / "src"]
    frontend_dir = _REPO_ROOT / "frontend"
    if frontend_dir.is_dir():
        roots.append(frontend_dir)

    banned = _BANNED_LLM_MODULES | _BANNED_SERIALIZATION_AND_SHAP_MODULES
    violations: list[str] = []

    for root in roots:
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if alias.name in banned or top in banned:
                            violations.append(f"{py_file}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    top = mod.split(".")[0]
                    if mod in banned or top in banned:
                        violations.append(f"{py_file}:{node.lineno}: from {mod} import ...")

    assert not violations, "Banned imports detected:\n" + "\n".join(violations)
