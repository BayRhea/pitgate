# PitGate — Open Agentic Web (OAW) Compliance Report

This document summarizes PitGate's Open Agentic Web / Doorframe discovery surface, deterministic runtime/bridge architecture, `$0.00` host-LLM + opt-in BYO-LLM security model, and verification status.

---

## 1. Discovery Endpoints & Manifests

All discovery documents are version-aligned (`v0.2.0`) and parity-checked across the repository root, `.well-known/`, `frontend/public/.well-known/` (with `.nojekyll` for GitHub Pages), and the FastAPI/Modal server.

| Artifact / Endpoint | Repository Path | Modal API URL | GitHub Pages URL |
| --- | --- | --- | --- |
| Network Manifest | [`pitgate.network.json`](pitgate.network.json) | `GET /pitgate.network.json` | — |
| Agent Manifest | [`agent-manifest.json`](agent-manifest.json) & [`.well-known/agent-manifest.json`](.well-known/agent-manifest.json) | `GET /.well-known/agent-manifest.json` | `https://bayrhea.github.io/pitgate/.well-known/agent-manifest.json` |
| Agent Card | [`.well-known/agent-card.json`](.well-known/agent-card.json) | `GET /.well-known/agent-card.json` | `https://bayrhea.github.io/pitgate/.well-known/agent-card.json` |
| MCP Discovery Manifest | [`agent-mcp.json`](agent-mcp.json) & [`.well-known/mcp.json`](.well-known/mcp.json) | `GET /.well-known/mcp.json` | `https://bayrhea.github.io/pitgate/.well-known/mcp.json` |
| Official MCP Registry Manifest | [`server.json`](server.json) | — | — |
| Stateless Streamable HTTP MCP | `src/pitgate/serving/modal_app.py` | `POST /mcp` | — |

- **Modal API Base URL:** `https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run`
- **Read-Only MCP Tools (`readOnlyHint=true`, `idempotentHint=true`):** `pitgate_get_certificate`, `pitgate_scan`, `pitgate_what_if`, `pitgate_get_schema`.

---

## 2. Deterministic Runtime & Bridge Architecture

| Layer | Module & Class | Responsibility |
| --- | --- | --- |
| **Runtime** | `runtime/agent_runtime.py` (`PitGateAgentRuntime`) | Loads and executes PitGate's fail-closed Overfitting Firewall and Pre-LLM Funnel deterministically with mandatory Point-in-Time `as_of_time` isolation, C++ Clustered SHAP, and `[p05, p95]` What-If bounds. Zero LLM calls, zero pickle. |
| **Bridge** | `bridge/oaw_bridge.py` (`PitGateOAWBridge`) | Exposes OAW-compatible request routing over Stateless Streamable HTTP MCP and REST JSON with per-minute rate limiting (`60 req/min`) and fail-closed SHA-256 certificate verification before dispatching inference. |

---

## 3. `$0.00` Host LLM Cost & Client-Side BYO-LLM Security Model

- **Server Runtime (`$0.00`):** PitGate never imports LLM SDKs or calls external LLM APIs in `src/`, `runtime/`, `bridge/`, or `frontend/` (enforced in CI by `zero-llm-ast-guard`).
- **Optional Browser BYO-LLM (`frontend/src/components/ByoLlmPanel.tsx`):**
  - **Opt-In & Keyless-First:** Users can copy a deterministic Firewall + 4-cluster SHAP + `[p05, p95]` What-If JSON/prompt handoff with zero API keys.
  - **Browser Memory Only:** Optional API keys live strictly in React `useState` (`type="password"`, `autoComplete="off"`, one-click `Clear Key`), are never persisted to `localStorage`/`sessionStorage`, and are never sent to PitGate servers.
  - **Fail-Closed Dispatch Lock:** Live browser `fetch()` calls are strictly blocked whenever the active `AuditCertificate.status !== "APPROVED"`. Only `https://` (or `http://localhost` / `http://127.0.0.1`) endpoints are accepted, with an `AbortController` timeout.

---

## 4. Verification Status & Single-Command Check

### Locally Verified Checks (Executed in CI & Local `.venv`)

Run the deterministic verifier and full adversarial + OAW test suite with a single command:

```bash
python scripts/verify_oaw_manifest.py && pytest -v
```

Verified locally on branch `feat/task-8-open-agentic-web`:
- `scripts/verify_oaw_manifest.py`: Validates all OAW/MCP manifests, 5/5 `.well-known/` & GitHub Pages parity checks, `.nojekyll`, `v0.2.0` version alignment, `$0.00` server LLM cost, 4/4 read-only MCP tools, and `runtime/` + `bridge/` importability & AST cleanliness.
- `zero-llm-ast-guard`: 0 forbidden LLM SDK imports across `src/`, `runtime/`, `bridge/`, and `frontend/`.
- `pytest -v`: Full adversarial, leakage canary, predictions audit, and OAW compliance suite (`tests/test_oaw_compliance.py`).

### Post-Merge Live Verification (Pending PR #9 Merge & Deploy)

External `doorframe` CLI validation against the live Modal API and GitHub Pages URLs has **not** yet been executed because PR #9 has not yet been merged and deployed. After PR #9 merges and GitHub Pages / Modal redeploy, run live endpoint checks against:
- `https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/.well-known/agent-manifest.json`
- `https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/.well-known/agent-card.json`
- `https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/.well-known/mcp.json`
- `https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/pitgate.network.json`
- `https://bayrhea.github.io/pitgate/.well-known/agent-manifest.json`
