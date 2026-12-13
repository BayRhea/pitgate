"""Single FastAPI + Stateless Streamable HTTP MCP serving surface for PitGate.

Design invariants:
- Fail-closed: only serves artifacts verified as `APPROVED` by `FunnelPredictor.from_artifact_dir`.
  Missing, `REJECTED`, or hash-tampered artifacts never serve predictions (HTTP 503 / RuntimeError).
- Cold-start safe: importing this module when `artifacts/` does not exist on disk never crashes.
- Zero LLM SDKs, zero `pickle`/`joblib`.
- Stateless Streamable HTTP MCP mounted at root (`app.mount("/", mcp_app)`) AFTER all custom
  REST routes to avoid `/mcp/mcp` double-prefix collisions, with `mcp.session_manager.run()`
  managed inside the FastAPI `lifespan`.
- Optional Modal ASGI wrapper activated only when `modal` is installed.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.types import ASGIApp, Receive, Scope, Send

def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _resolve_repo_root(file_path: Path | None = None) -> Path:
    """Resolve repository root safely even when mounted at `/root/modal_app.py`."""
    resolved = (file_path if file_path is not None else Path(__file__)).resolve()
    for candidate in (resolved.parent, *resolved.parents):
        if _safe_exists(candidate / "specs" / "audit_policy.yaml") or _safe_exists(
            candidate / "pyproject.toml"
        ):
            return candidate
    env_root = os.environ.get("PITGATE_REPO_ROOT")
    if env_root:
        return Path(env_root)
    modal_root = Path("/root/pitgate")
    if _safe_exists(modal_root):
        return modal_root
    return resolved.parent


_REPO_ROOT = _resolve_repo_root()
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.core.features import (
    ECONOMIC_CLUSTERS,
    FEATURE_CLUSTERS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
)
from pitgate.firewall.gate import _serialize_certificate_payload
from pitgate.firewall.predictions_audit import (
    MAX_PREDICTION_COLUMNS,
    MAX_PREDICTION_TRIALS,
    PredictionSchemaError,
    audit_predictions,
    compute_predictions_audit_advisories,
)
from pitgate.funnel.predictor import FunnelPredictor, WhatIfResult
from pitgate.pit_store.store import PITStore
from specs.contracts import (
    AuditCertificate,
    AuditPredictionsRequest,
    ScanRequest,
    ScanResponse,
    WhatIfRequest,
)

DEFAULT_ARTIFACT_DIR: Path = _REPO_ROOT / "artifacts" / "demo_approved"
DEFAULT_RATE_LIMIT_PER_MINUTE: int = 60
MAX_AUDIT_PREDICTIONS_BODY_BYTES: int = 1_048_576  # 1 MiB raw HTTP body limit

_OAW_MANIFEST_PATHS: dict[str, str] = {
    "/.well-known/agent-manifest.json": ".well-known/agent-manifest.json",
    "/.well-known/agent-card.json": ".well-known/agent-card.json",
    "/.well-known/mcp.json": ".well-known/mcp.json",
    "/agent-manifest.json": "agent-manifest.json",
    "/agent-mcp.json": "agent-mcp.json",
    "/pitgate.network.json": "pitgate.network.json",
}


def _load_oaw_manifest(relative_path: str) -> dict[str, Any]:
    """Load an embedded Open Agentic Web JSON discovery manifest from `_REPO_ROOT`."""
    manifest_path = _REPO_ROOT / relative_path
    if not _safe_exists(manifest_path):
        raise HTTPException(
            status_code=404,
            detail=f"OAW discovery manifest not found: {relative_path}",
        )
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load OAW discovery manifest '{relative_path}': {exc}",
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=500,
            detail=f"OAW discovery manifest '{relative_path}' must be a JSON object.",
        )
    return payload

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def _resolve_rate_limit(rate_limit_per_minute: int | None) -> int:
    """Resolve effective per-minute IP rate limit (`0` disables limiting)."""
    if rate_limit_per_minute is not None:
        return max(0, int(rate_limit_per_minute))
    raw = os.environ.get("PITGATE_RATE_LIMIT_PER_MIN")
    if raw is None or not raw.strip():
        return DEFAULT_RATE_LIMIT_PER_MINUTE
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return DEFAULT_RATE_LIMIT_PER_MINUTE


def _build_transport_security() -> TransportSecuritySettings:
    """Configure MCP transport security for live hosts (`*.modal.run` friendly)."""
    raw_hosts = os.environ.get("PITGATE_MCP_ALLOWED_HOSTS", "").strip()
    if not raw_hosts or raw_hosts == "*":
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    allowed_hosts = [h.strip() for h in raw_hosts.split(",") if h.strip()]
    if not allowed_hosts:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
    )


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP 60-second sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.get(client_ip)
            if bucket is None:
                bucket = deque()
                self._hits[client_ip] = bucket
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                return False, retry_after
            bucket.append(now)
            return True, 0


class _RateLimitMiddleware:
    """Pure ASGI IP sliding-window rate limiter exempting `/healthz` and `OPTIONS`."""

    def __init__(self, app: ASGIApp, *, max_requests: int) -> None:
        self.app = app
        self.limiter = _SlidingWindowRateLimiter(max_requests=max_requests)

    @staticmethod
    def _extract_client_ip(scope: Scope) -> str:
        for raw_name, raw_value in scope.get("headers", ()):
            if raw_name.lower() == b"x-forwarded-for":
                parts = [
                    p.strip()
                    for p in raw_value.decode("latin-1").split(",")
                    if p.strip()
                ]
                if parts:
                    # Trust the rightmost proxy-appended IP, never the spoofable leftmost value.
                    return parts[-1]
        client = scope.get("client")
        if client and client[0]:
            return str(client[0])
        return "unknown"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "")).upper()
        path = str(scope.get("path", ""))
        if method == "OPTIONS" or path == "/healthz":
            await self.app(scope, receive, send)
            return

        client_ip = self._extract_client_ip(scope)
        allowed, retry_after = self.limiter.check(client_ip)
        if not allowed:
            response = JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again later."},
                headers={"Retry-After": str(retry_after)},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


class _AuditBodyLimitMiddleware:
    """Pure ASGI raw-byte guard enforcing a 1 MiB ceiling on POST /v1/audit-predictions
    strictly before JSON or Pydantic parsing (returns HTTP 413)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int = MAX_AUDIT_PREDICTIONS_BODY_BYTES,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or str(scope.get("method", "")).upper() != "POST"
            or str(scope.get("path", "")) != "/v1/audit-predictions"
        ):
            await self.app(scope, receive, send)
            return

        # Fast-reject via Content-Length before reading body
        for raw_name, raw_value in scope.get("headers", ()):
            if raw_name.lower() == b"content-length":
                try:
                    declared_len = int(raw_value.decode("latin-1").strip())
                except ValueError:
                    declared_len = -1
                if declared_len > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Payload too large: {declared_len} bytes exceeds "
                                f"limit of {self.max_bytes} bytes."
                            )
                        },
                    )
                    await response(scope, receive, send)
                    return

        # Stream-count raw chunks (protects against chunked transfer or spoofed Content-Length)
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            chunk = message.get("body", b"")
            if chunk:
                total_bytes += len(chunk)
                if total_bytes > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Payload too large: body exceeds limit of "
                                f"{self.max_bytes} bytes."
                            )
                        },
                    )
                    await response(scope, receive, send)
                    return
                chunks.append(chunk)
            if not message.get("more_body", False):
                break

        full_body = b"".join(chunks)
        body_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


class _ServingContext:
    """Holds fail-closed predictor state and Point-in-Time market data source."""

    def __init__(
        self,
        *,
        predictor: FunnelPredictor | None = None,
        artifact_dir: Path | str | None = None,
        pit_store: PITStore | pd.DataFrame | None = None,
        data_path: Path | str | None = None,
    ) -> None:
        self.predictor: FunnelPredictor | None = predictor
        self.load_error: str | None = None
        self.artifact_dir: Path | None = Path(artifact_dir) if artifact_dir is not None else None
        self.data: PITStore | pd.DataFrame | None = pit_store

        if self.predictor is None:
            resolved_dir = self.artifact_dir or Path(
                os.environ.get("PITGATE_ARTIFACT_DIR", str(DEFAULT_ARTIFACT_DIR))
            )
            self.artifact_dir = resolved_dir
            try:
                self.predictor = FunnelPredictor.from_artifact_dir(resolved_dir)
            except Exception as exc:
                self.predictor = None
                self.load_error = str(exc)

        if self.data is None:
            raw_data_path = data_path or os.environ.get("PITGATE_DATA_PATH")
            if raw_data_path:
                candidate = Path(raw_data_path)
                if candidate.exists():
                    self.data = PITStore(candidate)

    def require_predictor(self) -> FunnelPredictor:
        if self.predictor is None:
            reason = self.load_error or "No APPROVED PitGate artifact loaded."
            raise RuntimeError(f"PitGate fail-closed: {reason}")
        return self.predictor

    def require_data(self) -> PITStore | pd.DataFrame:
        if self.data is None:
            raise RuntimeError(
                "PitGate fail-closed: no Point-in-Time data store configured "
                "(set pit_store or PITGATE_DATA_PATH)."
            )
        return self.data


def _build_mcp_server(ctx: _ServingContext) -> MCPServer:
    """Create the stateless read-only MCPServer exposing 4 PitGate tools."""
    mcp = MCPServer(
        name="pitgate",
        title="PitGate Pre-LLM Funnel",
        instructions=(
            "Deterministic Overfitting Firewall & Explainable Pre-LLM Middleware. "
            "All tools are read-only and strictly Point-in-Time (as_of_time mandatory)."
        ),
        version="0.1.0",
    )

    @mcp.tool(
        name="pitgate_get_certificate",
        description="Return the SHA-256 signed AuditCertificate for the active APPROVED model.",
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def pitgate_get_certificate() -> dict[str, Any]:
        predictor = ctx.require_predictor()
        return predictor.certificate.model_dump(mode="json")

    @mcp.tool(
        name="pitgate_scan",
        description=(
            "Run a strictly Point-in-Time Pre-LLM Funnel scan for one or more symbols "
            "at an explicit UTC ISO-8601 as_of_time."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def pitgate_scan(
        symbols: list[str],
        as_of_time: str,
        threshold: float = 0.5,
        include_shap: bool = True,
        include_what_if: bool = False,
    ) -> dict[str, Any]:
        predictor = ctx.require_predictor()
        data = ctx.require_data()
        req = ScanRequest(
            symbols=symbols,
            as_of_time=as_of_time,  # type: ignore[arg-type]
            threshold=threshold,
            include_shap=include_shap,
            include_what_if=include_what_if,
        )
        resp = predictor.scan(req, data=data)
        return resp.model_dump(mode="json")

    @mcp.tool(
        name="pitgate_what_if",
        description=(
            "Evaluate [p05, p95]-bounded feature overrides and closest single-feature "
            "decision flip thresholds at an explicit UTC ISO-8601 as_of_time."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def pitgate_what_if(
        symbol: str,
        as_of_time: str,
        overrides: dict[str, float],
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        predictor = ctx.require_predictor()
        data = ctx.require_data()
        req = WhatIfRequest(
            symbol=symbol,
            as_of_time=as_of_time,  # type: ignore[arg-type]
            overrides=overrides,
            threshold=threshold,
        )
        result = predictor.what_if(req, data=data)
        return result.model_dump(mode="json")

    @mcp.tool(
        name="pitgate_get_schema",
        description=(
            "Return the canonical 24-feature schema hash, 4 economic clusters, "
            "and active dev [p05, p95] bounds when an APPROVED artifact is loaded."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def pitgate_get_schema() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "economic_clusters": list(ECONOMIC_CLUSTERS),
            "feature_clusters": dict(FEATURE_CLUSTERS),
            "model_loaded": ctx.predictor is not None,
        }
        if ctx.predictor is not None:
            payload["certificate_sha256"] = ctx.predictor.certificate.certificate_sha256
            payload["feature_quantiles_p05_p95"] = ctx.predictor.feature_quantiles_p05_p95
        return payload

    return mcp


def create_app(
    *,
    artifact_dir: Path | str | None = None,
    pit_store: PITStore | pd.DataFrame | None = None,
    data_path: Path | str | None = None,
    predictor: FunnelPredictor | None = None,
    cors_origins: list[str] | None = None,
    rate_limit_per_minute: int | None = None,
    max_audit_body_bytes: int | None = None,
) -> FastAPI:
    """Build the unified PitGate FastAPI + Stateless Streamable HTTP MCP application."""
    ctx = _ServingContext(
        predictor=predictor,
        artifact_dir=artifact_dir,
        pit_store=pit_store,
        data_path=data_path,
    )
    mcp = _build_mcp_server(ctx)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=_build_transport_security(),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with mcp.session_manager.run():
            yield

    fastapi_app = FastAPI(
        title="PitGate Pre-LLM Funnel & MCP Server",
        version="0.1.0",
        description=(
            "Deterministic Overfitting Firewall & Explainable Pre-LLM Middleware "
            "(REST + Stateless Streamable HTTP MCP)."
        ),
        lifespan=lifespan,
    )

    effective_rate_limit = _resolve_rate_limit(rate_limit_per_minute)
    effective_body_limit = (
        max(0, int(max_audit_body_bytes))
        if max_audit_body_bytes is not None
        else (MAX_AUDIT_PREDICTIONS_BODY_BYTES if effective_rate_limit > 0 else 0)
    )
    if effective_body_limit > 0:
        fastapi_app.add_middleware(
            _AuditBodyLimitMiddleware,
            max_bytes=effective_body_limit,
        )

    if effective_rate_limit > 0:
        fastapi_app.add_middleware(
            _RateLimitMiddleware,
            max_requests=effective_rate_limit,
        )

    origins = cors_origins
    if origins is None:
        raw_origins = os.environ.get("PITGATE_CORS_ORIGINS", "*")
        origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]

    # Added AFTER rate limiter so CORSMiddleware is outermost (covers OPTIONS and 429).
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # Expose context and mcp instance on app.state for diagnostics/testing
    fastapi_app.state.pitgate_context = ctx
    fastapi_app.state.pitgate_mcp = mcp

    @fastapi_app.get("/healthz")
    def healthz() -> dict[str, Any]:
        loaded = ctx.predictor is not None
        return {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "model_status": ctx.predictor.certificate.status if loaded else "UNAVAILABLE",
            "certificate_sha256": (
                ctx.predictor.certificate.certificate_sha256 if loaded else None
            ),
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "error": None if loaded else ctx.load_error,
        }

    @fastapi_app.get("/v1/certificate", response_model=AuditCertificate)
    def get_certificate() -> AuditCertificate:
        try:
            active = ctx.require_predictor()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return active.certificate

    @fastapi_app.post("/v1/scan", response_model=ScanResponse)
    def scan(request: ScanRequest) -> ScanResponse:
        try:
            active = ctx.require_predictor()
            data = ctx.require_data()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        try:
            return active.scan(request, data=data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @fastapi_app.post("/v1/what-if", response_model=WhatIfResult)
    def what_if(request: WhatIfRequest) -> WhatIfResult:
        try:
            active = ctx.require_predictor()
            data = ctx.require_data()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        try:
            return active.what_if(request, data=data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @fastapi_app.post("/v1/audit-predictions", response_model=AuditCertificate)
    def audit_predictions_endpoint(request: AuditPredictionsRequest) -> JSONResponse:
        if request.n_trials > MAX_PREDICTION_TRIALS:
            raise HTTPException(
                status_code=422,
                detail=f"n_trials exceeds maximum allowed variants ({MAX_PREDICTION_TRIALS}).",
            )
        # Guard against oversized column schemas on dict/record inputs
        if request.records:
            first_keys = len(request.records[0].model_dump(mode="python"))
            if first_keys > MAX_PREDICTION_COLUMNS:
                raise HTTPException(
                    status_code=422,
                    detail=f"Too many columns ({first_keys} > {MAX_PREDICTION_COLUMNS}).",
                )
        try:
            cert = audit_predictions(
                request.records,
                model_id=request.model_id,
                n_trials=request.n_trials,
                cost_bps=request.cost_bps,
                decision_threshold=request.decision_threshold,
            )
        except (PredictionSchemaError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        advisories = compute_predictions_audit_advisories(
            request.records,
            n_trials=request.n_trials,
            cost_bps=request.cost_bps,
        )
        headers: dict[str, str] = {
            "X-PitGate-N-Trials-Disclaimer": str(
                advisories["self_reported_n_trials_disclaimer"]
            ),
        }
        if advisories.get("rho_mean") is not None:
            headers["X-PitGate-Cross-Sectional-Rho-Mean"] = str(advisories["rho_mean"])
            headers["X-PitGate-Cross-Sectional-Keff"] = str(advisories["k_effective"])
        if advisories.get("cross_sectional_correlation_warning"):
            headers["X-PitGate-Cross-Sectional-Warning"] = str(
                advisories["cross_sectional_correlation_warning"]
            )
        return JSONResponse(
            content=_serialize_certificate_payload(cert, exclude_signature=False),
            headers=headers,
        )

    @fastapi_app.get("/.well-known/agent-manifest.json")
    def get_well_known_agent_manifest() -> JSONResponse:
        return JSONResponse(content=_load_oaw_manifest(_OAW_MANIFEST_PATHS["/.well-known/agent-manifest.json"]))

    @fastapi_app.get("/.well-known/agent-card.json")
    def get_well_known_agent_card() -> JSONResponse:
        return JSONResponse(content=_load_oaw_manifest(_OAW_MANIFEST_PATHS["/.well-known/agent-card.json"]))

    @fastapi_app.get("/.well-known/mcp.json")
    def get_well_known_mcp() -> JSONResponse:
        return JSONResponse(content=_load_oaw_manifest(_OAW_MANIFEST_PATHS["/.well-known/mcp.json"]))

    @fastapi_app.get("/agent-manifest.json")
    def get_agent_manifest() -> JSONResponse:
        return JSONResponse(content=_load_oaw_manifest(_OAW_MANIFEST_PATHS["/agent-manifest.json"]))

    @fastapi_app.get("/agent-mcp.json")
    def get_agent_mcp() -> JSONResponse:
        return JSONResponse(content=_load_oaw_manifest(_OAW_MANIFEST_PATHS["/agent-mcp.json"]))

    @fastapi_app.get("/pitgate.network.json")
    def get_network_manifest() -> JSONResponse:
        return JSONResponse(content=_load_oaw_manifest(_OAW_MANIFEST_PATHS["/pitgate.network.json"]))

    # CRITICAL MOUNT RULE: mount MCP at root AFTER all custom REST routes
    # so Streamable HTTP serves at /mcp without /mcp/mcp double-prefixing.
    fastapi_app.mount("/", mcp_app)
    return fastapi_app


# Module-level ASGI app (cold-start safe when artifacts/ is absent on disk)
app: FastAPI = create_app()


# Optional Modal ASGI entrypoint (active only when `modal` deploy extra is installed)
try:
    import modal as _modal
except ImportError:  # pragma: no cover - deploy extra is optional in local/CI envs
    _modal = None

if _modal is not None:  # pragma: no cover - requires Modal deployment environment
    modal_app = _modal.App("pitgate-serving")

    _MODAL_ARTIFACT_DIR = "/root/pitgate/artifacts/demo_approved"
    _MODAL_DATA_PATH = "/root/pitgate/data/demo_planted_edge.parquet"

    modal_image = (
        _modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1")
        .pip_install(
            "duckdb>=1.0.0",
            "pyarrow>=15.0.0",
            "pandas>=2.1.0",
            "numpy>=1.26.0",
            "pydantic>=2.6.0,<3.0.0",
            "pyyaml>=6.0.0",
            "httpx>=0.27.0",
            "lightgbm>=4.7",
            "scikit-learn>=1.5.0",
            "scipy>=1.13.0",
            "fastapi>=0.115.0",
            "uvicorn>=0.32.0",
            "mcp>=2.3,<2.4",
        )
        .add_local_dir(
            str(_REPO_ROOT / "src"),
            remote_path="/root/pitgate/src",
            copy=True,
        )
        .add_local_dir(
            str(_REPO_ROOT / "specs"),
            remote_path="/root/pitgate/specs",
            copy=True,
        )
        .add_local_dir(
            str(_REPO_ROOT / "scripts"),
            remote_path="/root/pitgate/scripts",
            copy=True,
        )
        .add_local_dir(
            str(_REPO_ROOT / ".well-known"),
            remote_path="/root/pitgate/.well-known",
            copy=True,
        )
        .add_local_file(
            str(_REPO_ROOT / "pitgate.network.json"),
            remote_path="/root/pitgate/pitgate.network.json",
            copy=True,
        )
        .add_local_file(
            str(_REPO_ROOT / "agent-manifest.json"),
            remote_path="/root/pitgate/agent-manifest.json",
            copy=True,
        )
        .add_local_file(
            str(_REPO_ROOT / "agent-mcp.json"),
            remote_path="/root/pitgate/agent-mcp.json",
            copy=True,
        )
        .env(
            {
                "PYTHONPATH": "/root/pitgate/src:/root/pitgate",
                "PITGATE_ARTIFACT_DIR": _MODAL_ARTIFACT_DIR,
                "PITGATE_DATA_PATH": _MODAL_DATA_PATH,
                "PITGATE_CORS_ORIGINS": "*",
                "PITGATE_RATE_LIMIT_PER_MIN": str(DEFAULT_RATE_LIMIT_PER_MINUTE),
            }
        )
        .run_commands(
            f"python /root/pitgate/scripts/build_demo_artifact.py "
            f"--output-dir {_MODAL_ARTIFACT_DIR} "
            f"--pit-data-path {_MODAL_DATA_PATH}"
        )
    )

    @modal_app.function(
        image=modal_image,
        max_containers=2,
        scaledown_window=60,
    )
    @_modal.asgi_app()
    def modal_asgi_app() -> FastAPI:
        return create_app(
            artifact_dir=_MODAL_ARTIFACT_DIR,
            data_path=_MODAL_DATA_PATH,
        )
