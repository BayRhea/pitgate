"""Deterministic Open Agentic Web (OAW) runtime wrapper for PitGate.

Design invariants:
- Zero LLM SDK imports, zero live LLM calls ($0.00 server-side LLM cost).
- Zero `pickle` / `joblib` usage.
- Cold-start safe: constructing `PitGateAgentRuntime` without artifacts on disk never crashes.
- Fail-closed: `get_certificate`, `scan`, and `what_if` require a verified `APPROVED`
  `AuditCertificate` with a valid canonical SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def _ensure_repo_on_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    for candidate in (str(src_dir), str(repo_root)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    return repo_root


_REPO_ROOT = _ensure_repo_on_path()

from pitgate.core.features import (  # noqa: E402
    ECONOMIC_CLUSTERS,
    FEATURE_CLUSTERS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
)
from pitgate.firewall.gate import _serialize_certificate_payload  # noqa: E402
from pitgate.firewall.predictions_audit import (  # noqa: E402
    PredictionSchemaError,
    audit_predictions as run_audit_predictions,
)
from pitgate.funnel.predictor import FunnelPredictor  # noqa: E402
from pitgate.pit_store.store import PITStore  # noqa: E402
from specs.contracts import (  # noqa: E402
    AuditCertificate,
    AuditPredictionsRequest,
    ScanRequest,
    WhatIfRequest,
)

ALLOWED_MCP_TOOLS: tuple[str, ...] = (
    "pitgate_get_certificate",
    "pitgate_scan",
    "pitgate_what_if",
    "pitgate_get_schema",
)

DEFAULT_ARTIFACT_DIR: Path = _REPO_ROOT / "artifacts" / "demo_approved"


def compute_certificate_sha256(cert: AuditCertificate) -> str:
    """Compute canonical SHA-256 digest over the unsigned AuditCertificate payload."""
    payload = _serialize_certificate_payload(cert, exclude_signature=True)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_certificate_integrity(
    certificate: AuditCertificate | dict[str, Any],
    *,
    expected_sha256: str | None = None,
) -> AuditCertificate:
    """Fail-closed verification of AuditCertificate status and SHA-256 digest."""
    cert = (
        certificate
        if isinstance(certificate, AuditCertificate)
        else AuditCertificate.model_validate(certificate)
    )
    if cert.status != "APPROVED":
        raise RuntimeError(
            f"PitGate fail-closed: certificate status is '{cert.status}', expected 'APPROVED'."
        )
    computed = compute_certificate_sha256(cert)
    if cert.certificate_sha256 != computed:
        raise RuntimeError(
            "PitGate fail-closed: certificate_sha256 mismatch "
            f"(declared={cert.certificate_sha256}, computed={computed})."
        )
    if expected_sha256 is not None and cert.certificate_sha256 != expected_sha256:
        raise RuntimeError(
            "PitGate fail-closed: certificate_sha256 does not match pinned digest "
            f"(expected={expected_sha256}, actual={cert.certificate_sha256})."
        )
    return cert


class PitGateAgentRuntime:
    """Zero-LLM, cold-start-safe OAW runtime exposing PitGate's deterministic tools."""

    def __init__(
        self,
        *,
        predictor: FunnelPredictor | None = None,
        artifact_dir: Path | str | None = None,
        pit_store: PITStore | pd.DataFrame | None = None,
        data_path: Path | str | None = None,
        load_default_artifact: bool = True,
    ) -> None:
        self.predictor: FunnelPredictor | None = predictor
        self.load_error: str | None = None
        self.artifact_dir: Path | None = Path(artifact_dir) if artifact_dir is not None else None
        self.data: PITStore | pd.DataFrame | None = pit_store

        if self.predictor is None and (artifact_dir is not None or load_default_artifact):
            resolved_dir = self.artifact_dir or Path(
                os.environ.get("PITGATE_ARTIFACT_DIR", str(DEFAULT_ARTIFACT_DIR))
            )
            self.artifact_dir = resolved_dir
            try:
                loaded = FunnelPredictor.from_artifact_dir(resolved_dir)
                verify_certificate_integrity(loaded.certificate)
                self.predictor = loaded
            except Exception as exc:
                self.predictor = None
                self.load_error = str(exc)

        if self.data is None:
            raw_data_path = data_path or os.environ.get("PITGATE_DATA_PATH")
            if raw_data_path:
                candidate = Path(raw_data_path)
                if candidate.exists():
                    self.data = PITStore(candidate)

    def _require_predictor(self) -> FunnelPredictor:
        if self.predictor is None:
            reason = self.load_error or "No APPROVED PitGate artifact loaded."
            raise RuntimeError(f"PitGate fail-closed: {reason}")
        verify_certificate_integrity(self.predictor.certificate)
        return self.predictor

    def _require_data(self) -> PITStore | pd.DataFrame:
        if self.data is None:
            raise RuntimeError(
                "PitGate fail-closed: no Point-in-Time data store configured "
                "(set pit_store or PITGATE_DATA_PATH)."
            )
        return self.data

    def health(self) -> dict[str, Any]:
        loaded = self.predictor is not None
        return {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "model_status": self.predictor.certificate.status if loaded else "UNAVAILABLE",
            "certificate_sha256": (
                self.predictor.certificate.certificate_sha256 if loaded else None
            ),
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "server_llm_cost_usd": 0.0,
            "deterministic": True,
            "error": None if loaded else self.load_error,
        }

    def describe_capabilities(self) -> dict[str, Any]:
        return {
            "id": "io.github.BayRhea/pitgate",
            "version": "0.2.0",
            "deterministic": True,
            "zero_server_llm": True,
            "server_llm_cost_usd": 0.0,
            "fail_closed": True,
            "mcp_tools": list(ALLOWED_MCP_TOOLS),
            "strategy_agnostic_audit": True,
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "model_loaded": self.predictor is not None,
        }

    def get_certificate(self) -> dict[str, Any]:
        predictor = self._require_predictor()
        return _serialize_certificate_payload(predictor.certificate, exclude_signature=False)

    def get_schema(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "economic_clusters": list(ECONOMIC_CLUSTERS),
            "feature_clusters": dict(FEATURE_CLUSTERS),
            "model_loaded": self.predictor is not None,
        }
        if self.predictor is not None:
            payload["certificate_sha256"] = self.predictor.certificate.certificate_sha256
            payload["feature_quantiles_p05_p95"] = self.predictor.feature_quantiles_p05_p95
        return payload

    def scan(
        self,
        *,
        symbols: list[str],
        as_of_time: str,
        threshold: float = 0.5,
        include_shap: bool = True,
        include_what_if: bool = False,
    ) -> dict[str, Any]:
        predictor = self._require_predictor()
        data = self._require_data()
        req = ScanRequest(
            symbols=symbols,
            as_of_time=as_of_time,  # type: ignore[arg-type]
            threshold=threshold,
            include_shap=include_shap,
            include_what_if=include_what_if,
        )
        return predictor.scan(req, data=data).model_dump(mode="json")

    def what_if(
        self,
        *,
        symbol: str,
        as_of_time: str,
        overrides: dict[str, float],
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        predictor = self._require_predictor()
        data = self._require_data()
        req = WhatIfRequest(
            symbol=symbol,
            as_of_time=as_of_time,  # type: ignore[arg-type]
            overrides=overrides,
            threshold=threshold,
        )
        return predictor.what_if(req, data=data).model_dump(mode="json")

    def audit_predictions(self, request: AuditPredictionsRequest | dict[str, Any]) -> dict[str, Any]:
        req = (
            request
            if isinstance(request, AuditPredictionsRequest)
            else AuditPredictionsRequest.model_validate(request)
        )
        try:
            cert = run_audit_predictions(
                req.records,
                model_id=req.model_id,
                n_trials=req.n_trials,
                cost_bps=req.cost_bps,
                decision_threshold=req.decision_threshold,
            )
        except (PredictionSchemaError, ValueError) as exc:
            raise ValueError(str(exc)) from exc
        return _serialize_certificate_payload(cert, exclude_signature=False)

    def dispatch_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        if tool_name == "pitgate_get_certificate":
            return self.get_certificate()
        if tool_name == "pitgate_get_schema":
            return self.get_schema()
        if tool_name == "pitgate_scan":
            return self.scan(
                symbols=args["symbols"],
                as_of_time=args["as_of_time"],
                threshold=float(args.get("threshold", 0.5)),
                include_shap=bool(args.get("include_shap", True)),
                include_what_if=bool(args.get("include_what_if", False)),
            )
        if tool_name == "pitgate_what_if":
            return self.what_if(
                symbol=args["symbol"],
                as_of_time=args["as_of_time"],
                overrides=args["overrides"],
                threshold=float(args.get("threshold", 0.5)),
            )
        raise ValueError(
            f"Unsupported MCP tool '{tool_name}'. Allowed tools: {', '.join(ALLOWED_MCP_TOOLS)}"
        )
