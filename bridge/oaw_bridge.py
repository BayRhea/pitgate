"""Deterministic inter-agent HTTP/MCP bridge for PitGate (OAW / Doorframe).

Design invariants:
- Zero LLM SDK imports, zero live LLM calls ($0.00 server-side LLM cost).
- Zero `pickle` / `joblib` usage.
- Supports both in-process execution (via an injected `PitGateAgentRuntime` or an
  `httpx.Client` / ASGI transport) and remote HTTP/MCP calls without requiring
  outbound network access in tests.
- Enforces fail-closed SHA-256 AuditCertificate verification (`status == "APPROVED"`
  and canonical `certificate_sha256` match) and respects per-minute rate limits.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any

import httpx

from runtime.agent_runtime import (
    ALLOWED_MCP_TOOLS,
    PitGateAgentRuntime,
    verify_certificate_integrity,
)

DEFAULT_API_BASE_URL = (
    "https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run"
)
DEFAULT_RATE_LIMIT_PER_MINUTE = 60


class CertificateVerificationError(RuntimeError):
    """Raised when an AuditCertificate fails fail-closed status or SHA-256 checks."""


class RateLimitError(RuntimeError):
    """Raised when local or remote rate limits are exceeded."""

    def __init__(self, message: str, *, retry_after: int = 1) -> None:
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))


class _BridgeRateLimiter:
    """Thread-safe 60-second sliding-window throttle for bridge invocations."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max(0, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        if self.max_requests <= 0:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            while self._hits and self._hits[0] <= cutoff:
                self._hits.popleft()
            if len(self._hits) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - self._hits[0])))
                raise RateLimitError(
                    f"Bridge rate limit exceeded ({self.max_requests}/min).",
                    retry_after=retry_after,
                )
            self._hits.append(now)


class PitGateOAWBridge:
    """Fail-closed OAW bridge routing MCP tool calls and `/v1/audit-predictions`."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_API_BASE_URL,
        runtime: PitGateAgentRuntime | None = None,
        http_client: httpx.Client | None = None,
        max_requests_per_minute: int = DEFAULT_RATE_LIMIT_PER_MINUTE,
        expected_certificate_sha256: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._runtime = runtime
        self._http_client = http_client
        self._owns_client = False
        self._timeout_seconds = float(timeout_seconds)
        self._limiter = _BridgeRateLimiter(max_requests=max_requests_per_minute)
        self.expected_certificate_sha256 = expected_certificate_sha256
        self._rpc_id = 0
        self._rpc_lock = threading.Lock()

    def _get_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(
                base_url=self.base_url,
                timeout=self._timeout_seconds,
            )
            self._owns_client = True
        return self._http_client

    def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            self._http_client.close()
            self._http_client = None
            self._owns_client = False

    def __enter__(self) -> PitGateOAWBridge:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _next_rpc_id(self) -> int:
        with self._rpc_lock:
            self._rpc_id += 1
            return self._rpc_id

    @staticmethod
    def verify_certificate(
        certificate_payload: dict[str, Any],
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Fail-closed SHA-256 and APPROVED status verification for AuditCertificate."""
        try:
            verified = verify_certificate_integrity(
                certificate_payload,
                expected_sha256=expected_sha256,
            )
        except Exception as exc:
            raise CertificateVerificationError(str(exc)) from exc
        return verified.model_dump(mode="json")

    def _handle_http_response(self, response: httpx.Response) -> dict[str, Any]:
        if response.status_code == 429:
            retry_raw = response.headers.get("Retry-After", "1")
            retry_after = int(retry_raw) if retry_raw.isdigit() else 1
            raise RateLimitError(
                "Upstream PitGate server returned HTTP 429 Too Many Requests.",
                retry_after=retry_after,
            )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Unexpected non-object JSON payload from PitGate.")
        return payload

    def discover_manifest(self, path: str = "/.well-known/agent-manifest.json") -> dict[str, Any]:
        """Fetch an OAW discovery manifest via the configured HTTP/ASGI transport."""
        self._limiter.acquire()
        if self._http_client is None and self._runtime is not None:
            return self._runtime.describe_capabilities()
        client = self._get_client()
        response = client.get(path)
        return self._handle_http_response(response)

    def get_verified_certificate(
        self,
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Fetch and cryptographically verify the active APPROVED AuditCertificate."""
        pinned = (
            expected_sha256
            if expected_sha256 is not None
            else self.expected_certificate_sha256
        )
        raw = self.call_mcp_tool("pitgate_get_certificate")
        return self.verify_certificate(raw, expected_sha256=pinned)

    def call_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        verify_active_certificate: bool = False,
    ) -> dict[str, Any]:
        """Invoke one of the 4 read-only PitGate MCP tools deterministically."""
        if tool_name not in ALLOWED_MCP_TOOLS:
            raise ValueError(
                f"Tool '{tool_name}' is not allowed. Allowed tools: {', '.join(ALLOWED_MCP_TOOLS)}"
            )
        self._limiter.acquire()

        if verify_active_certificate and tool_name != "pitgate_get_certificate":
            self.get_verified_certificate()

        if self._runtime is not None:
            result = self._runtime.dispatch_mcp_tool(tool_name, arguments)
        else:
            client = self._get_client()
            rpc_payload = {
                "jsonrpc": "2.0",
                "id": self._next_rpc_id(),
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": dict(arguments or {}),
                },
            }
            response = client.post(
                "/mcp",
                json=rpc_payload,
                headers={"Accept": "application/json, text/event-stream"},
            )
            envelope = self._handle_http_response(response)
            if "error" in envelope:
                raise RuntimeError(f"MCP error calling '{tool_name}': {envelope['error']}")
            rpc_result = envelope.get("result", {})
            if isinstance(rpc_result, dict) and rpc_result.get("isError"):
                raise RuntimeError(f"MCP tool '{tool_name}' failed: {rpc_result}")
            structured = (
                rpc_result.get("structuredContent")
                if isinstance(rpc_result, dict)
                else None
            )
            if isinstance(structured, dict):
                result = structured
            elif isinstance(rpc_result, dict):
                result = rpc_result
            else:
                raise RuntimeError(f"Unexpected MCP result shape for '{tool_name}'.")

        if tool_name == "pitgate_get_certificate":
            return self.verify_certificate(
                result,
                expected_sha256=self.expected_certificate_sha256,
            )
        return result

    def audit_predictions(
        self,
        request_payload: dict[str, Any],
        *,
        require_approved: bool = False,
    ) -> dict[str, Any]:
        """Call strategy-agnostic `POST /v1/audit-predictions` (or in-process runtime)."""
        self._limiter.acquire()
        if self._runtime is not None:
            cert_payload = self._runtime.audit_predictions(request_payload)
        else:
            client = self._get_client()
            response = client.post("/v1/audit-predictions", json=request_payload)
            cert_payload = self._handle_http_response(response)

        if require_approved:
            return self.verify_certificate(
                cert_payload,
                expected_sha256=self.expected_certificate_sha256,
            )
        return cert_payload
