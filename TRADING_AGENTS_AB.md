# TradingAgents-Style 3-Configuration A/B Benchmark (`PitGate` Pre-LLM Firewall & Funnel)

> **Honesty & Zero-LLM Disclosure:** This benchmark imports **zero LLM SDKs** and executes **zero live LLM API calls** (`$0.00` runtime cost).
> - **Actually Measured (Deterministic CPU):** PitGate Firewall `APPROVED`/`REJECTED` verdicts (`run_firewall_audit` & `audit_predictions`), funnel pass/filter counts at `tau = 0.65`, and PitGate CPU p50/p95 latencies (ms).
> - **Deterministically Modeled:** Downstream 15-call `TradingAgents`-style multi-agent debate costs and wall-clock latencies are computed directly from the **measured** forwarded candidate counts using explicit, conservative December 2026 Budget and Frontier token tariffs.
> - **Strict Domain Separation:** Controlled synthetic sandbox (`planted_edge_sandbox`, `APPROVED`) results are **never** mixed with real-market 4h Hyperliquid perpetuals (`exp4_honest_causal`, `REJECTED`).

- **Generated (UTC):** `2026-12-13T11:05:00Z`
- **Command:** `/home/ubuntu/pitgate/.venv/bin/python benchmarks/trading_agents_ab.py` (offline, zero API keys, cold-start CI safe)
- **Real-Market Provenance:** `local_verified_artifact` (`exp4_honest_causal`, `certificate_sha256=0b5b8ed7ad6eb064...`)

---

## 1. Transparent Pricing & Loop Assumptions (December 2026 Conservative)

| Parameter | Value | Notes |
| --- | ---: | --- |
| Multi-agent calls per forwarded decision | `15` calls | 4 analysts, 2 researchers, research mgr, trader, 3 risk debaters, risk judge, portfolio mgr, 2 synthesis turns |
| Sequential debate rounds per decision | `8` rounds | Parallel analyst stage + sequential debate/judge rounds |
| Config A & B tokens / call | `1,800` in / `450` out | Raw OHLCV + indicator prompt context (`33,750` tokens / decision) |
| Config C tokens / call (on `APPROVED`) | `1,200` in / `450` out | Compact C++ Clustered SHAP + What-If JSON summary (`24,750` tokens / decision) |
| **Budget Tier** (Dec 2026 conservative) | `$0.30` / 1M in, `$1.20` / 1M out | Flash / mini / Haiku-class (`0.60s` / round) |
| **Frontier Tier** (Dec 2026 conservative) | `$3.00` / 1M in, `$15.00` / 1M out | Sonnet / Pro / flagship-class (`1.50s` / round) |
| PitGate Runtime LLM Cost | **`$0.00` (0%)** | Enforced by `zero-llm-ast-guard` across `src/` and `frontend/` |

---

## 2. Three Configurations Compared

- **Config A (Naive Multi-Agent Loop):** No overfitting firewall and no pre-LLM funnel. Fires all 15 LLM calls on every `(bar x symbol)` candidate, including leaky, pure-noise, uncalibrated, and real-market `REJECTED` strategies.
- **Config B (Prompt / Heuristic Guard Only):** Applies a causal rolling-median volatility heuristic (or raw probability cutoff) to skip quiet bars, **but lacks a cryptographic PIT/CPCV overfitting firewall**—so it still runs downstream multi-agent loops on leaky and overfit strategies.
- **Config C (PitGate-Gated Pre-LLM Funnel):** Fail-closed SHA-256 `APPROVED` certificate check + calibrated LightGBM C++ Clustered SHAP threshold (`tau = 0.65`). Blocks `REJECTED` strategies **100% (`0` calls)** and forwards only high-probability calibrated candidates on `APPROVED` models with compact SHAP JSON context.

---

## 3. Synthetic Red-Team, External Audit & Controlled Sandbox Results

> **Synthetic Upper-Bound Notice (`planted_edge_sandbox`):** `planted_edge_sandbox` is a controlled **synthetic upper-bound** validation sandbox used to verify end-to-end Firewall approval and Pre-LLM Funnel triage under a strong planted signal—never a claim of live-market alpha or expected production call-reduction floor.

| Scenario | Firewall Status | Configuration | Evaluated | Forwarded | Downstream LLM Calls | Call Reduction vs A | PitGate CPU p50 / p95 (ms) | Modeled Budget Cost | Modeled Frontier Cost | Modeled Frontier Latency | Blocks Unverified? |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `redteam_lookahead_leak` | `REJECTED` | Config A (Naive 15-Call Loop) | 180 | 180 | 2,700 | 0.0% | — | `$2.92` | `$32.80` | `2160.0s` | NO |
| `redteam_lookahead_leak` | `REJECTED` | Config B (Prompt/Heuristic Guard) | 180 | 82 | 1,230 | 54.4% | — | `$1.33` | `$14.94` | `984.0s` | NO |
| `redteam_lookahead_leak` | `REJECTED` | Config C (PitGate Fail-Closed Funnel) | 180 | 0 | 0 | 100.0% | 0.10 / 0.20 | `$0.00` | `$0.00` | `0.0s` | **YES (0 calls)** |
| `redteam_noise` | `REJECTED` | Config A (Naive 15-Call Loop) | 180 | 180 | 2,700 | 0.0% | — | `$2.92` | `$32.80` | `2160.0s` | NO |
| `redteam_noise` | `REJECTED` | Config B (Prompt/Heuristic Guard) | 180 | 93 | 1,395 | 48.3% | — | `$1.51` | `$16.95` | `1116.0s` | NO |
| `redteam_noise` | `REJECTED` | Config C (PitGate Fail-Closed Funnel) | 180 | 0 | 0 | 100.0% | 0.10 / 0.20 | `$0.00` | `$0.00` | `0.0s` | **YES (0 calls)** |
| `external_uncalibrated_predictions` | `REJECTED` | Config A (Naive 15-Call Loop) | 180 | 180 | 2,700 | 0.0% | — | `$2.92` | `$32.80` | `2160.0s` | NO |
| `external_uncalibrated_predictions` | `REJECTED` | Config B (Prompt/Heuristic Guard) | 180 | 102 | 1,530 | 43.3% | — | `$1.65` | `$18.59` | `1224.0s` | NO |
| `external_uncalibrated_predictions` | `REJECTED` | Config C (PitGate Fail-Closed Funnel) | 180 | 0 | 0 | 100.0% | 0.10 / 0.20 | `$0.00` | `$0.00` | `0.0s` | **YES (0 calls)** |
| `planted_edge_sandbox` | `APPROVED` | Config A (Naive 15-Call Loop) | 180 | 180 | 2,700 | 0.0% | — | `$2.92` | `$32.80` | `2160.0s` | N/A (`APPROVED`) |
| `planted_edge_sandbox` | `APPROVED` | Config B (Prompt/Heuristic Guard) | 180 | 99 | 1,485 | 45.0% | — | `$1.60` | `$18.04` | `1188.0s` | N/A (`APPROVED`) |
| `planted_edge_sandbox` | `APPROVED` | Config C (PitGate Fail-Closed Funnel) | 180 | 49 | 735 | 72.8% | 58.28 / 59.36 | `$0.66` | `$7.61` | `598.5s` | N/A (`APPROVED`) |

### Sandbox Key Takeaway (`planted_edge_sandbox`, `APPROVED`, `tau = 0.65`)

- **Measured Call Reduction (Config C vs Config A):** **72.8%** (`735` vs `2,700` downstream LLM calls over `180` candidates).
- **Modeled Cost Reduction (with compact SHAP JSON context):** **77.3%** Budget (`$2.92` → `$0.66`), **76.8%** Frontier (`$32.80` → `$7.61`).
- **Measured PitGate Pre-Filter Overhead:** `p50 = 58.28 ms`, `p95 = 59.36 ms` per 3-symbol scan (`$0.00` PitGate LLM cost).

---

## 4. Real-Market 4h Hyperliquid Audit Section (Strictly Separated)

In [REAL_MARKET_AUDIT.md](REAL_MARKET_AUDIT.md), PitGate audited **24,990** live-fetched closed `4h` perpetual bars across 5 Hyperliquid markets (`ARB`, `AVAX`, `BTC`, `ETH`, `SOL`). The strictly causal baseline (`exp4_honest_causal`) achieved `holdout_auc = 0.517209`, `holdout_sharpe = 0.00`, `PBO = 0.80`, and was honestly **`REJECTED`** (`certificate_sha256 = 0b5b8ed7ad6eb064e7c448055397a7d5bb93610edecc80df5eaa96a48c3f2600`).

Evaluating a `300`-decision window (`60` bars × `5` perpetuals) on this `REJECTED` real-market baseline:

| Scenario | Firewall Status | Configuration | Evaluated | Forwarded | Downstream LLM Calls | Call Reduction vs A | Modeled Budget Cost | Modeled Frontier Cost | Blocks Unverified? |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `real_market_4h_exp4_honest_causal` | `REJECTED` | Config A (Naive 15-Call Loop) | 300 | 300 | 4,500 | 0.0% | `$4.86` | `$54.67` | NO |
| `real_market_4h_exp4_honest_causal` | `REJECTED` | Config B (Prompt/Heuristic Guard) | 300 | 150 | 2,250 | 50.0% | `$2.43` | `$27.34` | NO |
| `real_market_4h_exp4_honest_causal` | `REJECTED` | Config C (PitGate Fail-Closed Funnel) | 300 | 0 | 0 | 100.0% | `$0.00` | `$0.00` | **YES (0 calls)** |

**Real-Market Protection Takeaway:** Without PitGate, Config A wastes **`4,500`** LLM calls (`$4.86` Budget / `$54.67` Frontier per `300` decisions) debating signals from a strategy that failed out-of-sample net-of-cost validation. Config C fails closed on the signed `REJECTED` certificate and blocks **100% (`0` downstream calls, `$0.00` wasted spend)**.
