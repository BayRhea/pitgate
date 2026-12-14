<!-- mcp-name: io.github.BayRhea/pitgate -->
# PitGate

[![CI Adversarial Tests](https://github.com/BayRhea/pitgate/actions/workflows/ci_adversarial_tests.yml/badge.svg?branch=main)](https://github.com/BayRhea/pitgate/actions/workflows/ci_adversarial_tests.yml)
[![PyPI pitgate](https://img.shields.io/pypi/v/pitgate?label=PyPI%20pitgate)](https://pypi.org/project/pitgate/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Doorframe OAW](https://img.shields.io/badge/Doorframe%20OAW-26%2F26%20Pass-brightgreen)](https://bayrhea.github.io/pitgate/)

**PitGate** is a **Deterministic Overfitting Firewall & Explainable Pre-LLM Middleware for Autonomous Quant & DeFi Agents** (`$0.00` runtime LLM cost).

It catches **3/3 (100%)** red-team leakage/overfitting traps, enforces honest **`REJECTED`** protection on **24,990** real Hyperliquid 4h bars anchored on-chain via [Base Sepolia EAS](https://base-sepolia.easscan.org/attestation/view/0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa), and cuts downstream LLM debate calls by **72.8%** (`58.28 ms` p50 CPU pre-filter) in a controlled synthetic sandbox—via strict Point-in-Time (`as_of_time`) causality, purged CPCV, and fail-closed LightGBM + C++ Clustered SHAP triage.

> [!IMPORTANT]
> **No Live Alpha / Not a Trading Bot:** PitGate is deterministic verification and pre-LLM triage middleware, not an automated trading bot or live execution engine. All passing validation figures reported for `planted_edge_sandbox` come from a **controlled synthetic validation sandbox** used exclusively to verify end-to-end Firewall approval, calibration, SHAP explainability, and serving integrity—not a claim of live-market alpha. On real 4h Hyperliquid perpetuals ([REAL_MARKET_AUDIT.md](REAL_MARKET_AUDIT.md)), PitGate honestly **`REJECTED`** the causal baseline (`exp4_honest_causal`, `holdout_auc = 0.5172`, `holdout_sharpe = 0.00`).

### Live Endpoints & Distribution (`v0.2.0`)

- **Live Zero-LLM Dashboard:** https://bayrhea.github.io/pitgate/
- **Live Modal API Docs (Swagger UI):** https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/docs
- **Live Health Check (`/healthz`):** https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/healthz
- **Stateless Streamable HTTP MCP:** `POST https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/mcp`
- **PyPI Package:** `pip install pitgate` (https://pypi.org/project/pitgate/)
- **MCP Registry Manifest:** [`server.json`](server.json) (`io.github.BayRhea/pitgate`, `v0.2.0`)

---

## Core Guarantees & Status

| Guarantee | Specification |
| --- | --- |
| **License** | MIT License |
| **Runtime LLM Cost** | **Zero-LLM Runtime (`$0.00`)** — enforced by CI AST guard across `src/` and `frontend/` |
| **Serialization** | **Zero-Pickle** — LightGBM `.txt` model weights + pure JSON metadata/calibrator (`audit_certificate.json`) |
| **Causality Lock** | **Mandatory `as_of_time` PIT Store** — DuckDB/Parquet UTC-microsecond isolation by `symbol` |
| **Agent Protocol** | **Stateless Streamable HTTP `mcp==2.3.0`** — root-mounted at `POST /mcp` with 4 read-only tools ([`server.json`](server.json)) |
| **Strategy-Agnostic Audit** | **`pitgate audit-predictions` CLI & `POST /v1/audit-predictions`** — Purged CSCV PBO, DSR, ECE, Spiegelhalter Z, Average Uniqueness |
| **Verification Suite** | **Adversarial & Contract Tests (`pytest -v`)** — leakage canary, CPCV integrity, red-team rejection, predictions audit, A/B & Zero-LLM guards |

---

## System Architecture

```mermaid
flowchart LR
    A["PIT Store (HyperliquidAdapter / ParquetSampleAdapter, mandatory as_of_time)"] --> B["Causal Features (24 float32, 4 clusters) & Triple-Barrier Labeling"]
    B --> C["Overfitting Firewall (Purged CPCV N=10 k=2 + 1000x Leakage Canary)"]
    C -->|"REJECTED"| D["Fail-Closed Block (No Artifact Served)"]
    C -->|"APPROVED"| E["SHA-256 Signed audit_certificate.json + LightGBM .txt + JSON Calibrator"]
    E --> F["Fail-Closed Pre-LLM Funnel (0-1 Calibrated Score + C++ Clustered SHAP + p05/p95 What-If)"]
    F --> G["FastAPI REST (/healthz, /v1/*)"]
    F --> H["Root-Mounted Stateless MCP (POST /mcp)"]
    F --> I["Zero-LLM React Dashboard (frontend/)"]
```

---

## 60-Second Quickstart

### 1. Install or Run Adversarial Test Suite

```bash
# Install from PyPI
pip install pitgate

# Or clone & run tests locally
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
pytest -v
```

### 2. Strategy-Agnostic Prediction Audit (CLI & REST)

Audit any external model's timestamped CSV/Parquet predictions (`symbol`, `decision_time`, `as_of_time`, `exit_time`, `horizon`, `predicted_prob`, `y_true`, `net_return` or `gross_return`) with fail-closed exit codes (`0` = `APPROVED`, `2` = `REJECTED`):

```bash
pitgate audit-predictions \
  --input predictions.parquet \
  --output audit_certificate.json \
  --model-id my-external-strategy \
  --n-trials 20 \
  --cost-bps 15.0
```

Or via REST (`POST /v1/audit-predictions`):

```bash
curl -sS -X POST "https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/v1/audit-predictions" \
  -H "Content-Type: application/json" \
  -d '{"model_id":"my-external-strategy","n_trials":20,"cost_bps":15.0,"decision_threshold":0.5,"records":[...]}'
```

### 3. Reproduce Benchmarks (Offline, Zero API Keys)

```bash
python benchmarks/run_all.py
python benchmarks/trading_agents_ab.py
```

### 3. Build Demo Artifact & Launch FastAPI + Stateless MCP Server

```bash
# Build a deterministic Firewall-APPROVED bundle into artifacts/demo_approved/
python scripts/build_demo_artifact.py

# Start unified REST + Stateless Streamable HTTP MCP server (POST /mcp)
PITGATE_ARTIFACT_DIR=artifacts/demo_approved \
PITGATE_DATA_PATH=data/sample_dataset.parquet \
uvicorn pitgate.serving.modal_app:app --host 0.0.0.0 --port 8000
```

### 4. Launch the Zero-LLM Dashboard (`frontend/`)

Requires Node.js 20+:

```bash
cd frontend
npm install
npm run dev
```

To verify TypeScript type-checking and production bundle compilation:

```bash
cd frontend
npx tsc --noEmit && npm run build
```

---

## Verified Benchmarks

All numbers below are directly verified in [BENCHMARK.md](BENCHMARK.md) via offline execution (`python benchmarks/run_all.py`, zero external API keys).

### Overfitting Firewall: Red-Team Rejection vs. Synthetic Sandbox

- **Red-Team Rejection Rate:** **3/3 (100.0%) `REJECTED`**
- **Synthetic Sandbox (`planted_edge_sandbox`):** **`APPROVED`** (Holdout AUC `0.777`, PBO `0.067`, ECE `0.014`)

| Scenario | Category | Expected | Actual | PBO | DSR | BSS | ECE | Holdout AUC | Holdout Sharpe | Gate Note |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `redteam_noise` | Red-Team (Zero Edge) | `REJECTED` | **`REJECTED`** | 1.000 | 0.000 | -0.002 | 0.024 | 0.500 | 0.00 | `pbo_exceeded:1.0000>0.2000` |
| `redteam_lookahead_leak` | Red-Team (Lookahead Leak) | `REJECTED` | **`REJECTED`** | 0.000 | 1.000 | -0.037 | 0.074 | 0.527 | -3.41 | `bss_below_min:-0.0368<0.0000` |
| `redteam_global_scaler` | Red-Team (Global Scaler Leak) | `REJECTED` | **`REJECTED`** | 1.000 | 0.000 | -0.003 | 0.048 | 0.591 | 0.00 | `leakage_canary_failed` |
| `planted_edge_sandbox` | Synthetic Sandbox (Causal) | `APPROVED` | **`APPROVED`** | 0.067 | 1.000 | 0.239 | 0.014 | 0.777 | 40.29 | `ALL_GATES_PASSED` |

### Pre-LLM Funnel Latency & Downstream Cost Reduction

| Operation | p50 Latency | p95 Latency | Filter / Cost Impact | PitGate Runtime LLM Cost |
| --- | ---: | ---: | --- | ---: |
| `POST /v1/scan` (3 symbols, calibrated score) | 56.73 ms | 57.46 ms | Pre-LLM triage | **`$0.00` (0%)** |
| `POST /v1/scan` (3 symbols, + C++ Clustered SHAP) | 57.32 ms | 58.69 ms | Exact TreeSHAP attribution | **`$0.00` (0%)** |
| `POST /v1/what-if` (1 symbol, `[p05, p95]` + flip thresholds) | 29.59 ms | 37.86 ms | Bounded sensitivity | **`$0.00` (0%)** |
| **Downstream LLM Filter Rate** (threshold `0.65`) | — | — | **72.8% filtered** (`131/180`) & **72.8% cost reduction** (`$120.00` -> `$32.67` / 10k scans) | **`$0.00` (0%)** |

### Real-Market Audit: Hyperliquid 4h Perpetuals ([REAL_MARKET_AUDIT.md](REAL_MARKET_AUDIT.md))

Audited on **24,990** live-fetched closed `4h` bars across 5 Hyperliquid perpetuals (`ARB`, `AVAX`, `BTC`, `ETH`, `SOL`, `2024-09-01` → `2026-12-13` UTC, `cost_bps = 15.0`, locked `specs/audit_policy.yaml`):

| Experiment | Verdict | Causality | Holdout AUC | Holdout Sharpe | PBO | DSR | ECE |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_future_leakage` (Next-bar leak) | **`REJECTED`** | `False` | `0.8420` | `21.03` | `0.000` | `1.000` | `0.020` |
| `exp2_global_scaler` (Full-sample scaler) | **`REJECTED`** | `False` | `0.5164` | `0.00` | `0.756` | `0.000` | `0.023` |
| `exp3_overoptimized_noise` (Causal noise) | **`REJECTED`** | `True` | `0.5021` | `0.00` | `0.800` | `0.000` | `0.024` |
| `exp4_honest_causal` (Causal baseline) | **`REJECTED`** | `True` | `0.5172` | `0.00` | `0.800` | `0.000` | `0.023` |

> PitGate caught both leakage experiments via its causality canary and **honestly rejected** the causal real-market baseline (`exp4_honest_causal`) because modest raw discrimination did not survive 15 bps round-trip costs. We do not loosen policy thresholds or claim unmeasured alpha.

### TradingAgents-Style 3-Configuration A/B Comparison ([TRADING_AGENTS_AB.md](TRADING_AGENTS_AB.md))

Deterministic offline comparison (`$0.00` runtime LLM cost) measuring real PitGate verdicts, pass rates (`tau = 0.65`), and CPU latencies while modeling a 15-call multi-agent debate loop under conservative December 2026 Budget (`$0.30/$1.20` per 1M) and Frontier (`$3.00/$15.00` per 1M) tariffs:

| Scenario & Domain | Firewall Status | Config A (Naive 15-Call) | Config B (Heuristic Guard) | Config C (PitGate Fail-Closed) | Config C Call Reduction |
| --- | :---: | ---: | ---: | ---: | ---: |
| `redteam_lookahead_leak` (Synthetic Red-Team) | `REJECTED` | 2,700 calls | 1,230 calls (unblocked) | **0 calls** | **100.0%** |
| `external_uncalibrated_predictions` (`audit_predictions`) | `REJECTED` | 2,700 calls | 1,530 calls (unblocked) | **0 calls** | **100.0%** |
| `planted_edge_sandbox` (Synthetic Sandbox, `tau=0.65`) | `APPROVED` | 2,700 calls (`$32.80` Frontier) | 1,485 calls (`$18.04` Frontier) | **735 calls (`$7.61` Frontier)** | **72.8%** (`76.8%` cost) |
| `real_market_4h_exp4_honest_causal` (Real Market, 300 dec.) | `REJECTED` | 4,500 calls (`$54.67` Frontier) | 2,250 calls (`$27.34` Frontier) | **0 calls (`$0.00`)** | **100.0%** |

---

## REST API & Read-Only MCP Surface

The FastAPI server (`pitgate.serving.modal_app:app`) mounts Stateless Streamable HTTP MCP at root (`POST /mcp`) after all REST endpoints.

### REST Endpoints

| Method & Path | Purpose |
| --- | --- |
| `GET /healthz` | Cold-start safe health check reporting model load status, certificate hash, and feature schema hash |
| `GET /v1/certificate` | Returns the active SHA-256 signed `AuditCertificate` (HTTP 503 if fail-closed) |
| `POST /v1/scan` | Scores requested symbols strictly as of `as_of_time`, filters below threshold, and attaches C++ Clustered SHAP |
| `POST /v1/what-if` | Evaluates `[p05, p95]`-bounded feature overrides and nearest single-feature decision flip thresholds |
| `POST /v1/audit-predictions` | Strategy-agnostic audit of external timestamped predictions returning a signed `AuditCertificate` |

### MCP Tools (`POST /mcp`, Read-Only)

| MCP Tool Name | Annotations | Description |
| --- | --- | --- |
| `pitgate_get_certificate` | `readOnlyHint=true`, `idempotentHint=true` | Returns the SHA-256 signed `AuditCertificate` for the active `APPROVED` model |
| `pitgate_scan` | `readOnlyHint=true`, `idempotentHint=true` | Runs a strictly Point-in-Time Pre-LLM Funnel scan at an explicit UTC ISO-8601 `as_of_time` |
| `pitgate_what_if` | `readOnlyHint=true`, `idempotentHint=true` | Evaluates `[p05, p95]`-bounded overrides and closest single-feature flip thresholds at `as_of_time` |
| `pitgate_get_schema` | `readOnlyHint=true`, `idempotentHint=true` | Returns the canonical 24-feature schema SHA-256, 4 economic clusters, and active `[p05, p95]` bounds |

---

## Open Agentic Web (OAW) & Discovery

PitGate publishes Open Agentic Web / Doorframe discovery manifests parity-checked across the repository root, `.well-known/`, GitHub Pages (`frontend/public/.well-known/` + `.nojekyll`), and the Modal FastAPI server (see [OAW_COMPLIANCE.md](OAW_COMPLIANCE.md)):

- **Discovery Manifests:** [`pitgate.network.json`](pitgate.network.json), [`/.well-known/agent-manifest.json`](.well-known/agent-manifest.json), [`/.well-known/agent-card.json`](.well-known/agent-card.json), [`/.well-known/mcp.json`](.well-known/mcp.json), and [`server.json`](server.json).
- **Deterministic Runtime & Bridge:** `runtime/agent_runtime.py` (`PitGateAgentRuntime`) and `bridge/oaw_bridge.py` (`PitGateOAWBridge`) enforce fail-closed SHA-256 certificate checks, Point-in-Time `as_of_time` isolation, and `$0.00` host LLM cost.
- **Optional Browser BYO-LLM Panel:** The dashboard includes an opt-in, zero-SDK client-side BYO-LLM panel (`frontend/src/components/ByoLlmPanel.tsx`) with keyless deterministic JSON/prompt export, browser-memory-only key handling (zero `localStorage`, never sent to PitGate servers), and a fail-closed lock when `certificate.status !== "APPROVED"`.
- **Single-Command Verification:** Run `python scripts/verify_oaw_manifest.py` to verify all OAW manifests, `.well-known/` parity, `$0.00` cost guarantees, and `runtime/` + `bridge/` AST cleanliness.

---

## Base Sepolia EAS On-Chain Attestation (`$0` Testnet)

PitGate supports deterministic **Ethereum Attestation Service (EAS)** anchoring of audit certificates on **Base Sepolia** (`chainId = 84532`, `0x14a34`) with zero private keys and zero Web3 library bloat:

- **Contracts:** SchemaRegistry `0x4200000000000000000000000000000000000020`, EAS `0x4200000000000000000000000000000000000021`.
- **Canonical Schema & Deterministic `schemaUID`:** `bytes32 certificateSha256, string modelId, string auditStatus, string datasetSha256, uint64 auditedAtUnix, string policyVersion` -> [`0x876a8ad34df22093efe2f18c1c2ac839a54053bca55e5b90c475e2c5d42dfbf1`](https://base-sepolia.easscan.org/schema/view/0x876a8ad34df22093efe2f18c1c2ac839a54053bca55e5b90c475e2c5d42dfbf1) (`keccak256(abi.encodePacked(schema, 0x00..00, true))`).
- **EAS Trust Boundary (Schema #2891):** The on-chain Schema #2891 creator address (`0xB42F...`) is the `MetaMask: Gas Station 3` relayer (not a privileged PitGate authority). The schema is permissionless with `resolver = 0x0000000000000000000000000000000000000000` (no on-chain verifier contract) and `revocable = true` (attester-revocable); independent off-chain canonical SHA-256 verification remains authoritative.
- **Confirmed On-Chain 4h Real-Market Attestation (`exp4_honest_causal`, `REJECTED`):**
  - **Attestation UID:** [`0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa`](https://base-sepolia.easscan.org/attestation/view/0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa) (EASScan)
  - **Transaction Hash:** [`0x03543b6b821cc61915c8c6d727ac0a46684fdfb6e6d277beee345ecb9b823b97`](https://sepolia.basescan.org/tx/0x03543b6b821cc61915c8c6d727ac0a46684fdfb6e6d277beee345ecb9b823b97) (BaseScan)
  - **Verified Record:** [`attestations/base_sepolia_real_market_4h.json`](attestations/base_sepolia_real_market_4h.json)
- **2-Click Browser Signing:** Open the **Base Sepolia EAS** tab at https://bayrhea.github.io/pitgate/ to connect MetaMask (`window.ethereum` EIP-1193), verify/register the schema, and submit an on-chain attestation directly from your browser (strictly fail-closed on non-Base-Sepolia networks).
- **CLI Preparation & Cold-Start Verifier:** Run `python scripts/prepare_eas_attestation.py --json` to generate deterministic `schemaUid`, `registerCalldata`, `attestCalldata`, and an unsigned EIP-712 Off-Chain v2 draft for `exp4_honest_causal` (no on-chain `attestationUid` is fabricated prior to wallet confirmation).

---

## Zero-Trust Security & Governance

- **Fail-Closed Artifact Loading:** `FunnelPredictor.from_artifact_dir` verifies `status == "APPROVED"` and recomputes SHA-256 digests (`artifact_sha256`, `certificate_sha256`, `feature_schema_sha256`) before serving. Missing, `REJECTED`, or tampered bundles raise `RuntimeError` / HTTP `503`.
- **Zero-Pickle Persistence:** No `pickle`, `joblib`, or `.pkl` files exist anywhere in PitGate. Models persist as LightGBM `.txt` boosters alongside pure JSON calibrators and certificates.
- **Zero-LLM AST Guard (`zero-llm-ast-guard`):** CI parses every `.py` file in `src/` via Python `ast` and scans `.ts`/`.tsx`/`.js`/`.jsx` files in `frontend/` to enforce **0 forbidden LLM SDK imports** at runtime.
- **Locked Policy & Test Tamper Guard (`test-tamper-guard`):** `specs/audit_policy.yaml` and existing `tests/` files are protected in our multi-model adversarial CI against modification or deletion unless explicitly approved via the `pm-approved-spec-change` PR label.
