# PitGate Benchmark Report

> **Positioning:** PitGate is a **Deterministic Overfitting Firewall & Explainable Pre-LLM Middleware**.
> It enforces strict Point-in-Time (`as_of_time`) causality, CPCV + PBO/DSR/calibration gates, and
> fail-closed LightGBM + C++ Clustered SHAP pre-filtering with **0% runtime LLM cost**.
>
> **Synthetic Sandbox Notice:** The `planted_edge_sandbox` dataset is a **controlled synthetic validation sandbox**
> used solely to verify end-to-end Firewall approval, calibration, and serving integrity. It makes **no claim of live-market alpha**.

- **Generated (UTC):** `2026-12-13T04:27:13Z`
- **Command:** `.venv/bin/python benchmarks/run_all.py` (offline, zero external API keys)
- **Red-Team Rejection Rate:** **3/3 (100.0%)**
- **Synthetic Sandbox Validation:** **APPROVED** (Holdout AUC `0.777`, PBO `0.067`)

## 1. Overfitting Firewall: Red-Team Rejection vs. Synthetic Sandbox Validation

| Scenario | Category | Expected | Actual | PBO | DSR | BSS | ECE | Holdout AUC | Holdout Sharpe | Time (s) | Gate Note |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `redteam_noise` | Red-Team (Zero Edge) | `REJECTED` | **`REJECTED`** | 1.000 | 0.000 | -0.002 | 0.024 | 0.500 | 0.00 | 0.95 | `pbo_exceeded:1.0000>0.2000` |
| `redteam_lookahead_leak` | Red-Team (Lookahead Leak) | `REJECTED` | **`REJECTED`** | 0.000 | 1.000 | -0.037 | 0.074 | 0.527 | -3.41 | 1.70 | `bss_below_min:-0.0368<0.0000` |
| `redteam_global_scaler` | Red-Team (Global Scaler Leak) | `REJECTED` | **`REJECTED`** | 1.000 | 0.000 | -0.003 | 0.048 | 0.591 | 0.00 | 1.30 | `leakage_canary_failed` |
| `planted_edge_sandbox` | Synthetic Sandbox (Causal) | `APPROVED` | **`APPROVED`** | 0.067 | 1.000 | 0.239 | 0.014 | 0.777 | 40.29 | 3.09 | `ALL_GATES_PASSED` |

## 2. Pre-LLM Funnel Latency & Estimated LLM Cost Reduction

| Operation | Iterations | p50 Latency (ms) | p95 Latency (ms) | PitGate Runtime LLM Cost |
| --- | ---: | ---: | ---: | ---: |
| POST /v1/scan (3 symbols, calibrated score) | 60 | 56.73 | 57.46 | `$0.00` (0%) |
| POST /v1/scan (3 symbols, + C++ Clustered SHAP) | 60 | 57.32 | 58.69 | `$0.00` (0%) |
| POST /v1/what-if (1 symbol, [p05,p95] + flip thresholds) | 30 | 29.59 | 37.86 | `$0.00` (0%) |

### Estimated Downstream LLM Token & Cost Reduction (Per 10,000 Candidate Evaluations)

- **Measured Funnel Filter Rate (threshold `0.65`):** **72.8%** (`131/180` candidates filtered before LLM invocation)
- **Illustrative Direct-LLM Baseline:** 2,000 input + 400 output tokens/call at `$3.00/1M` input + `$15.00/1M` output (`$0.012`/call)

| Architecture | LLM Calls / 10k Scans | Estimated LLM Tokens / 10k | Estimated Downstream LLM Cost / 10k | PitGate Middleware LLM Cost | Cost Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct LLM (No Funnel) | 10,000 | 24,000,000 | `$120.00` | N/A | 0.0% |
| PitGate Pre-LLM Funnel + LLM | 2,722 | 6,533,333 | `$32.67` | **`$0.00` (0%)** | **72.8%** |
