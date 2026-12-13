# PitGate

**PitGate** is a **Deterministic Overfitting Firewall & Explainable Pre-LLM Middleware for Autonomous Quant & DeFi Agents**.

It enforces strict Point-in-Time (`as_of_time`) data causality, combinatorial purged cross-validation (CPCV) + overfitting/calibration gates, and fail-closed LightGBM + C++ Clustered SHAP pre-filtering—delivering verifiable audit certificates and deterministic signal triage with **$0.00 runtime LLM cost**.

> [!IMPORTANT]
> **No Live Alpha / Not a Trading Bot:** PitGate is deterministic verification and pre-LLM triage middleware, not an automated trading bot or live execution engine. All passing validation figures reported for `planted_edge_sandbox` come from a **controlled synthetic validation sandbox** used exclusively to verify end-to-end Firewall approval, calibration, SHAP explainability, and serving integrity—not a claim of live-market alpha.

---

## Core Guarantees & Status

| Guarantee | Specification |
| --- | --- |
| **License** | MIT License |
| **Runtime LLM Cost** | **Zero-LLM Runtime (`$0.00`)** — enforced by CI AST guard across `src/` and `frontend/` |
| **Serialization** | **Zero-Pickle** — LightGBM `.txt` model weights + pure JSON metadata/calibrator (`audit_certificate.json`) |
| **Causality Lock** | **Mandatory `as_of_time` PIT Store** — DuckDB/Parquet UTC-microsecond isolation by `symbol` |
| **Agent Protocol** | **Stateless Streamable HTTP `mcp==2.3.0`** — root-mounted at `POST /mcp` with 4 read-only tools |
| **Verification Suite** | **27/27 Adversarial Tests** — leakage canary, CPCV integrity, red-team rejection, XAI & Zero-LLM guards |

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

### 1. Environment & Adversarial Test Suite

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .

# Run all 27 adversarial tests
pytest -v
```

### 2. Reproduce Benchmarks (Offline, Zero API Keys)

```bash
python benchmarks/run_all.py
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

### MCP Tools (`POST /mcp`, Read-Only)

| MCP Tool Name | Annotations | Description |
| --- | --- | --- |
| `pitgate_get_certificate` | `readOnlyHint=true`, `idempotentHint=true` | Returns the SHA-256 signed `AuditCertificate` for the active `APPROVED` model |
| `pitgate_scan` | `readOnlyHint=true`, `idempotentHint=true` | Runs a strictly Point-in-Time Pre-LLM Funnel scan at an explicit UTC ISO-8601 `as_of_time` |
| `pitgate_what_if` | `readOnlyHint=true`, `idempotentHint=true` | Evaluates `[p05, p95]`-bounded overrides and closest single-feature flip thresholds at `as_of_time` |
| `pitgate_get_schema` | `readOnlyHint=true`, `idempotentHint=true` | Returns the canonical 24-feature schema SHA-256, 4 economic clusters, and active `[p05, p95]` bounds |

---

## Zero-Trust Security & Governance

- **Fail-Closed Artifact Loading:** `FunnelPredictor.from_artifact_dir` verifies `status == "APPROVED"` and recomputes SHA-256 digests (`artifact_sha256`, `certificate_sha256`, `feature_schema_sha256`) before serving. Missing, `REJECTED`, or tampered bundles raise `RuntimeError` / HTTP `503`.
- **Zero-Pickle Persistence:** No `pickle`, `joblib`, or `.pkl` files exist anywhere in PitGate. Models persist as LightGBM `.txt` boosters alongside pure JSON calibrators and certificates.
- **Zero-LLM AST Guard (`zero-llm-ast-guard`):** CI parses every `.py` file in `src/` via Python `ast` and scans `.ts`/`.tsx`/`.js`/`.jsx` files in `frontend/` to enforce **0 forbidden LLM SDK imports** at runtime.
- **Locked Policy & Test Tamper Guard (`test-tamper-guard`):** `specs/audit_policy.yaml` and existing `tests/` files are protected in CI against modification or deletion unless explicitly approved via the `pm-approved-spec-change` PR label.
