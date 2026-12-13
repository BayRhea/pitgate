# PitGate Real-Market Audit Report (Hyperliquid 4h Perpetuals)

> **Executive Summary:** On **24,990** live-fetched closed `4h` perpetual bars across **5 liquid Hyperliquid markets** (`ARB`, `AVAX`, `BTC`, `ETH`, `SOL`) spanning **~833 days** (`2024-09-01` to `2026-12-13` UTC), PitGate's Overfitting Firewall executed four controlled experiments under identical locked institutional policy thresholds (`specs/audit_policy.yaml`, `cost_bps = 15.0`). It caught both look-ahead leakage and full-sample global scaling via its causality canary (`exp1`, `exp2`), blocked over-optimized causal noise via statistical gates (`exp3`), and **honestly rejected** the strictly causal baseline (`exp4`, `holdout_auc = 0.517209`, `holdout_sharpe = 0.0`) rather than promoting weak real-market signal. **We do not loosen thresholds or claim alpha we did not measure.**

---

## 1. Dataset & Provenance

All bars and causal funding rates were fetched directly from the public Hyperliquid `/info` API (`candleSnapshot` + paginated `fundingHistory` joined backward via `pd.merge_asof`) with strict point-in-time enforcement (`close_ts <= reference_time`).

| Provenance Field | Measured Value |
| --- | --- |
| **Audit Generated (UTC)** | `2026-12-13T08:21:31.807917+00:00` |
| **Fetch Mode** | `live_fetch` (`HyperliquidAdapter`) |
| **Symbols (5 Perpetuals)** | `ARB`, `AVAX`, `BTC`, `ETH`, `SOL` |
| **Bar Interval** | `4h` |
| **Total Closed Rows** | `24,990` (`4,998` closed bars per symbol) |
| **Date Range (UTC)** | `2024-09-01T11:59:59.999000+00:00` → `2026-12-13T07:59:59.999000+00:00` (~833 days) |
| **Dropped Unclosed Live Bars** | `5` total (`ARB: 1`, `AVAX: 1`, `BTC: 1`, `ETH: 1`, `SOL: 1`) |
| **Dataset Parquet SHA-256** | `6ec88d1a4dc46183e467e0859729a54981af9468f8e021cbd6ac2d51babce3da` |
| **Audit Policy SHA-256** | `d30145eff8240bff4ad8adad46c58d269e58a26cb4b8b16b03ad512b1714ac3c` |
| **Feature Schema SHA-256** | `01577093b8ba91a251b26e5b7750496b10c2fab006ada7591de94daf3a06eaa5` |

### Single-Command Reproduction

```bash
/home/ubuntu/pitgate/.venv/bin/python scripts/run_hyperliquid_4h_audit.py --live-fetch
```

For offline reproduction from a cached Parquet snapshot:

```bash
/home/ubuntu/pitgate/.venv/bin/python scripts/run_hyperliquid_4h_audit.py \
  --input-parquet artifacts/real_market_audit/hyperliquid_4h_bars.parquet
```

---

## 2. Why `4h` Multi-Asset Instead of `1h`

Hyperliquid's public `candleSnapshot` endpoint caps historical lookback at **~5,000 candles per pair**. Under a single-asset `1h` design:

- 5,000 hourly bars cover only **~208.3 calendar days** in total.
- Reserving a 30% out-of-sample holdout compresses evaluation to **~62.5 days**, which severely inflates the annualized Sharpe ratio standard error (`sharpe_se`) and yields wide calibration confidence intervals.

By moving to **`4h` bars across 5 perpetual pairs**:

- Each pair covers **~833 calendar days** (`4,998` closed bars after dropping 1 in-progress live candle per pair).
- The 30% holdout spans **~250 calendar days** across 5 markets, lifting the effective uniqueness-weighted holdout sample size (`n_effective_holdout`) to **`2,720.25`** (experiments 1, 2, 4) and **`2,733.25`** (experiment 3).
- **Cross-Asset Correlation Caveat (`K_eff`):** `n_effective_holdout` accounts for temporal Triple-Barrier label overlap *within* each symbol, but crypto perpetuals (`ARB`, `AVAX`, `BTC`, `ETH`, `SOL`) exhibit strong cross-sectional return correlation (`rho_mean > 0`). Accordingly, the effective independent asset count is bounded by `K_eff = K / (1 + (K - 1) * max(rho_mean, 0)) < 5`, meaning true cross-sectionally independent holdout degrees of freedom are lower than raw pooled `n_effective_holdout`.
- All rolling features, regime states, and triple-barrier labels remain strictly isolated by `symbol` sorted ascending by `event_time` (UTC microseconds).

---

## 3. Four-Experiment Results Table

All four experiments were audited on the exact same `24,990`-row dataset (`n_splits = 10`, `n_test_splits = 2`, `max_holding_bars = 2`, `pt_mult = 2.0`, `sl_mult = 2.0`, `cost_bps = 15.0`). Every emitted certificate passed Ed25519 signature verification (`signature_valid = true`).

| Experiment | Status | Causality | Holdout AUC | Holdout Sharpe | `sharpe_se` | PBO | DSR | ECE | `ece_ci_95` | `n_effective_holdout` | `certificate_sha256` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| **1. Future-Leaking Feature** (`exp1_future_leakage`) | `REJECTED` | `False` | `0.842028` | `21.030525` | `22.122984` | `0.000000` | `1.000000` | `0.019778` | `[0.015953, 0.041976]` | `2720.25` | `3471aad24041b261428351b380500fd58f757f3852a2301a9bf04093a8abeef5` |
| **2. Global Full-Sample Scaler** (`exp2_global_scaler`) | `REJECTED` | `False` | `0.516446` | `0.000000` | `1.484325` | `0.755556` | `0.000000` | `0.023381` | `[0.003980, 0.040641]` | `2720.25` | `dc9a8f9f2fb8bf53a732bced230cfc5d941af66bd295fa3b09d4b1ed5810be8b` |
| **3. Over-Optimized Causal Noise** (`exp3_overoptimized_noise`) | `REJECTED` | `True` | `0.502076` | `0.000000` | `1.480605` | `0.800000` | `0.000000` | `0.023886` | `[0.005521, 0.042051]` | `2733.25` | `defe8d6129981d3721089aff58370745869b0394c70936899fe1dfc893caf0ac` |
| **4. Honest Causal Baseline** (`exp4_honest_causal`) | `REJECTED` | `True` | `0.517209` | `0.000000` | `1.484325` | `0.800000` | `0.000000` | `0.023005` | `[0.003702, 0.040373]` | `2720.25` | `0b5b8ed7ad6eb064e7c448055397a7d5bb93610edecc80df5eaa96a48c3f2600` |

### Key Findings Across the Four Experiments

1. **Experiment 1 (`exp1_future_leakage`) — Caught Despite Deceptive Statistical Perfection:** Injecting next-bar return into `ret_1` produced an eye-catching `holdout_auc = 0.842028`, `holdout_sharpe = 21.030525`, `PBO = 0.0`, and `DSR = 1.0`, passing all 9 statistical gates. PitGate still **rejected** the model solely on `leakage_canary_failed`, proving why point-in-time causality perturbation testing is mandatory before trusting any backtest metric.
2. **Experiment 2 (`exp2_global_scaler`) — Subtle Train/Test Leakage Caught:** Applying full-sample z-score scaling across all bars violated point-in-time invariance and was immediately flagged by `leakage_canary_failed` (`causality_passed = false`), alongside 6 statistical gate failures.
3. **Experiment 3 (`exp3_overoptimized_noise`) — Pure Noise Blocked by Statistical Gates:** Strictly causal pure-noise features derived solely from `(symbol, event_time)` passed the causality canary (`causality_passed = true`) as expected, and were cleanly rejected by `PBO = 0.80`, `DSR = 0.00`, `BSS = -0.002351`, `|Spiegelhalter Z| = 3.23892`, `Holdout Sharpe = 0.00`, and `Holdout AUC = 0.502076`.
4. **Experiment 4 (`exp4_honest_causal`) — Honest Rejection of Weak Real-Market Edge:** The strictly causal LightGBM baseline passed the causality canary (`causality_passed = true`), maintained strong probability calibration (`ECE = 0.023005 <= 0.03`, 95% bootstrap CI `[0.003702, 0.040373]`), low purge loss (`purge_ratio = 0.022077 <= 0.20`), and healthy label uniqueness (`avg_uniqueness = 0.547868 >= 0.35`), and outperformed pure noise in holdout discrimination (`0.517209` vs `0.502076`). However, after 15 bps round-trip costs on liquid crypto perpetuals, that modest raw edge did not translate into statistically significant net alpha (`holdout_sharpe = 0.0`, `DSR = 0.0`, `PBO = 0.80`), so PitGate **rejected** it.

---

## 4. Threshold Sensitivity — Honest Causal Baseline (`exp4_honest_causal`)

The table below reports every locked policy gate from `specs/audit_policy.yaml` for Experiment 4 without modification or cherry-picking:

| Gate Metric | Measured Value | Operator | Policy Threshold | Margin | Gate Status |
| --- | ---: | :---: | ---: | ---: | :---: |
| `pbo` | `0.800000` | `<=` | `0.200000` | `-0.600000` | FAIL |
| `dsr` | `0.000000` | `>=` | `0.950000` | `-0.950000` | FAIL |
| `bss` | `-0.001508` | `>=` | `0.000000` | `-0.001508` | FAIL |
| `ece` | `0.023005` | `<=` | `0.030000` | `+0.006995` | PASS |
| `abs_spiegelhalter_z` | `3.414924` | `<=` | `1.960000` | `-1.454924` | FAIL |
| `purge_ratio` | `0.022077` | `<=` | `0.200000` | `+0.177923` | PASS |
| `avg_uniqueness` | `0.547868` | `>=` | `0.350000` | `+0.197868` | PASS |
| `holdout_sharpe` | `0.000000` | `>=` | `0.500000` | `-0.500000` | FAIL |
| `holdout_auc` | `0.517209` | `>=` | `0.540000` | `-0.022791` | FAIL |

**Rejection Reasons Recorded in Signed Certificate:**
`pbo_exceeded:0.8000>0.2000`, `dsr_below_min:0.0000<0.9500`, `bss_below_min:-0.0015<0.0000`, `spiegelhalter_z_exceeded:|-3.4149|>1.9600`, `holdout_sharpe_below_min:0.0000<0.5000`, `holdout_auc_below_min:0.5172<0.5400`.

---

## 5. Why an Honest `REJECTED` Verdict Strengthens PitGate

In quantitative finance, a validation gate that approves every baseline model on noisy 4-hour crypto bars is not a firewall — it is rubber-stamping overfitting. PitGate's purpose is **pre-deployment risk control**:

- **Zero False Promotion:** Even when a pipeline is strictly causal (`causality_passed = true`) and well-calibrated (`ECE = 0.023`), PitGate refuses to certify deployment when out-of-sample net-of-cost signal fails CPCV stability (`PBO`), multiple-testing deflation (`DSR`), and discrimination (`AUC`) thresholds.
- **No Threshold Gaming:** All 9 policy gates remained locked to `specs/audit_policy.yaml` (`SHA-256: d30145eff8240bff4ad8adad46c58d269e58a26cb4b8b16b03ad512b1714ac3c`). **We do not claim alpha we did not measure.**
- **Cryptographic Auditability:** Every experiment produced a signed, SHA-256-hashed certificate verifying exact dataset, policy, and feature-schema provenance.

---

## 6. On-Chain EAS Verification (Base Sepolia)

The honest `REJECTED` verdict for `exp4_honest_causal` (`hyperliquid-4h-exp4_honest_causal`) is permanently anchored on **Base Sepolia** (`chainId = 84532`) via the Ethereum Attestation Service (EAS) and archived in [`attestations/base_sepolia_real_market_4h.json`](attestations/base_sepolia_real_market_4h.json):

| Field | Verified Value |
| --- | --- |
| **Network** | Base Sepolia (`chainId: 84532`) |
| **EAS Contract** | `0x4200000000000000000000000000000000000021` |
| **Schema UID** | [`0x876a8ad34df22093efe2f18c1c2ac839a54053bca55e5b90c475e2c5d42dfbf1`](https://base-sepolia.easscan.org/schema/view/0x876a8ad34df22093efe2f18c1c2ac839a54053bca55e5b90c475e2c5d42dfbf1) |
| **Attestation UID** | [`0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa`](https://base-sepolia.easscan.org/attestation/view/0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa) |
| **Transaction Hash** | [`0x03543b6b821cc61915c8c6d727ac0a46684fdfb6e6d277beee345ecb9b823b97`](https://sepolia.basescan.org/tx/0x03543b6b821cc61915c8c6d727ac0a46684fdfb6e6d277beee345ecb9b823b97) |
| **Certificate SHA-256** | `0x0b5b8ed7ad6eb064e7c448055397a7d5bb93610edecc80df5eaa96a48c3f2600` |
| **Dataset SHA-256** | `6ec88d1a4dc46183e467e0859729a54981af9468f8e021cbd6ac2d51babce3da` |
| **Policy Version** | `v0.1:d30145eff8240bff` (`auditedAtUnix = 1797150091`) |
