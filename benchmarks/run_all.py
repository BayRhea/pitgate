"""Reproducible PitGate benchmark runner (zero external API keys).

Executes:
1. Overfitting Firewall verification:
   - Red-Team suite (100% rejection target): random-walk noise, train-only lookahead leak,
     and global future-leaking scaler canary.
   - Controlled synthetic `planted-edge` sandbox (APPROVED end-to-end validation).
2. Pre-LLM Funnel latency (p50 / p95 ms) and estimated LLM token/cost reduction
   compared to naive direct-to-LLM scanning (0% runtime LLM cost inside PitGate).

Writes results to `<repo_root>/BENCHMARK.md`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.core.features import FEATURE_NAMES, compute_features
from pitgate.core.labeling import (
    generate_planted_edge_dataset,
    generate_redteam_leaky_dataset,
    generate_redteam_noise_dataset,
)
from pitgate.firewall.gate import FirewallAuditResult, run_firewall_audit
from pitgate.funnel.predictor import FunnelPredictor
from specs.contracts import ScanRequest, WhatIfRequest

BENCHMARK_MD_PATH: Path = _REPO_ROOT / "BENCHMARK.md"


@dataclass(frozen=True)
class FirewallScenarioRow:
    scenario: str
    category: str
    expected: str
    actual: str
    pbo: float
    dsr: float
    bss: float
    ece: float
    holdout_auc: float
    holdout_sharpe: float
    elapsed_s: float
    primary_reason: str


@dataclass(frozen=True)
class LatencyScenarioRow:
    operation: str
    iterations: int
    p50_ms: float
    p95_ms: float
    pitgate_llm_cost_usd: float


def _global_scaler_leaky_features(df: pd.DataFrame) -> pd.DataFrame:
    """Red-Team adversarial feature function that leaks future mean/std across the full series."""
    out = compute_features(df)
    for col in ("ret_1", "ret_4", "vol_z_24"):
        series = out[col].astype("float64")
        std = float(series.std(ddof=0)) or 1.0
        out[col] = ((series - float(series.mean())) / std).astype("float32")
    return out


def _run_firewall_benchmarks(artifact_dir: Path) -> tuple[list[FirewallScenarioRow], pd.DataFrame]:
    rows: list[FirewallScenarioRow] = []

    # 1. Red-Team: Pure random-walk noise
    t0 = time.perf_counter()
    noise_df = generate_redteam_noise_dataset(
        n_bars_per_symbol=1200,
        symbols=("BTC", "ETH", "SOL"),
        seed=42,
    )
    noise_res = run_firewall_audit(
        raw_df=noise_df,
        model_id="bench-redteam-noise",
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        pt_mult=2.5,
        sl_mult=2.5,
        calibrator_method="beta",
        run_causality_check=True,
    )
    rows.append(_to_row("redteam_noise", "Red-Team (Zero Edge)", "REJECTED", noise_res, time.perf_counter() - t0))

    # 2. Red-Team: Train-only lookahead leakage
    t0 = time.perf_counter()
    leaky_df = generate_redteam_leaky_dataset(
        n_bars_per_symbol=1200,
        symbols=("BTC", "ETH", "SOL"),
        seed=1337,
    )
    leaky_res = run_firewall_audit(
        raw_df=leaky_df,
        model_id="bench-redteam-lookahead",
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        pt_mult=2.5,
        sl_mult=2.5,
        calibrator_method="beta",
        run_causality_check=True,
    )
    rows.append(_to_row("redteam_lookahead_leak", "Red-Team (Lookahead Leak)", "REJECTED", leaky_res, time.perf_counter() - t0))

    # 3. Red-Team: Global full-series scaler leakage (caught by causality canary)
    t0 = time.perf_counter()
    planted_small = generate_planted_edge_dataset(
        n_bars_per_symbol=1200,
        symbols=("BTC", "ETH", "SOL"),
        seed=2026,
    )
    scaler_res = run_firewall_audit(
        raw_df=planted_small,
        model_id="bench-redteam-global-scaler",
        feature_fn=_global_scaler_leaky_features,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        pt_mult=2.5,
        sl_mult=2.5,
        calibrator_method="beta",
        run_causality_check=True,
    )
    rows.append(_to_row("redteam_global_scaler", "Red-Team (Global Scaler Leak)", "REJECTED", scaler_res, time.perf_counter() - t0))

    # 4. Controlled synthetic planted-edge sandbox (end-to-end APPROVED validation)
    t0 = time.perf_counter()
    planted_df = generate_planted_edge_dataset(
        n_bars_per_symbol=2400,
        symbols=("BTC", "ETH", "SOL"),
        seed=2026,
    )
    planted_res = run_firewall_audit(
        raw_df=planted_df,
        model_id="bench-planted-edge-sandbox",
        output_dir=artifact_dir,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        pt_mult=2.5,
        sl_mult=2.5,
        calibrator_method="beta",
        run_causality_check=True,
    )
    rows.append(_to_row("planted_edge_sandbox", "Synthetic Sandbox (Causal)", "APPROVED", planted_res, time.perf_counter() - t0))

    return rows, planted_df


def _to_row(
    scenario: str,
    category: str,
    expected: str,
    result: FirewallAuditResult,
    elapsed_s: float,
) -> FirewallScenarioRow:
    m = result.certificate.metrics
    reason = result.certificate.reasons[0] if result.certificate.reasons else "ALL_GATES_PASSED"
    return FirewallScenarioRow(
        scenario=scenario,
        category=category,
        expected=expected,
        actual=result.certificate.status,
        pbo=m.pbo,
        dsr=m.dsr,
        bss=m.bss,
        ece=m.ece,
        holdout_auc=m.holdout_auc,
        holdout_sharpe=m.holdout_sharpe,
        elapsed_s=elapsed_s,
        primary_reason=reason,
    )


def _run_funnel_benchmarks(
    predictor: FunnelPredictor,
    planted_df: pd.DataFrame,
    *,
    n_scans: int = 60,
    n_what_if: int = 30,
    funnel_threshold: float = 0.65,
) -> tuple[list[LatencyScenarioRow], dict[str, float]]:
    symbols = ["BTC", "ETH", "SOL"]
    btc_times = (
        planted_df.loc[planted_df["symbol"] == "BTC", "event_time"]
        .sort_values()
        .reset_index(drop=True)
    )
    # Use tail timestamps with full warm-up history (last 120 bars)
    tail_times = btc_times.iloc[-n_scans:].tolist()

    # Pre-slice a compact rolling PIT window (last 400 bars per symbol) to simulate live serving buffer
    cutoff_start = btc_times.iloc[-(n_scans + 200)]
    serving_df = planted_df.loc[planted_df["event_time"] >= cutoff_start].reset_index(drop=True)

    # Warm-up call
    _ = predictor.scan(
        ScanRequest(symbols=symbols, as_of_time=tail_times[0], threshold=funnel_threshold, include_shap=True),
        data=serving_df,
    )

    scan_shap_ms: list[float] = []
    scan_fast_ms: list[float] = []
    total_candidates = 0
    total_passed = 0

    for ts in tail_times:
        req_shap = ScanRequest(
            symbols=symbols,
            as_of_time=ts,
            threshold=funnel_threshold,
            include_shap=True,
            include_what_if=False,
        )
        t0 = time.perf_counter()
        resp = predictor.scan(req_shap, data=serving_df)
        scan_shap_ms.append((time.perf_counter() - t0) * 1000.0)
        total_candidates += resp.passed_count + resp.filtered_count
        total_passed += resp.passed_count

        req_fast = ScanRequest(
            symbols=symbols,
            as_of_time=ts,
            threshold=funnel_threshold,
            include_shap=False,
            include_what_if=False,
        )
        t0 = time.perf_counter()
        _ = predictor.scan(req_fast, data=serving_df)
        scan_fast_ms.append((time.perf_counter() - t0) * 1000.0)

    what_if_ms: list[float] = []
    first_feat = FEATURE_NAMES[0]
    p95_val = predictor.feature_quantiles_p05_p95[first_feat]["p95"]
    for ts in tail_times[:n_what_if]:
        wi_req = WhatIfRequest(
            symbol="BTC",
            as_of_time=ts,
            overrides={first_feat: p95_val},
            threshold=funnel_threshold,
        )
        t0 = time.perf_counter()
        _ = predictor.what_if(wi_req, data=serving_df)
        what_if_ms.append((time.perf_counter() - t0) * 1000.0)

    latency_rows = [
        LatencyScenarioRow(
            operation="POST /v1/scan (3 symbols, calibrated score)",
            iterations=len(scan_fast_ms),
            p50_ms=float(np.percentile(scan_fast_ms, 50)),
            p95_ms=float(np.percentile(scan_fast_ms, 95)),
            pitgate_llm_cost_usd=0.0,
        ),
        LatencyScenarioRow(
            operation="POST /v1/scan (3 symbols, + C++ Clustered SHAP)",
            iterations=len(scan_shap_ms),
            p50_ms=float(np.percentile(scan_shap_ms, 50)),
            p95_ms=float(np.percentile(scan_shap_ms, 95)),
            pitgate_llm_cost_usd=0.0,
        ),
        LatencyScenarioRow(
            operation="POST /v1/what-if (1 symbol, [p05,p95] + flip thresholds)",
            iterations=len(what_if_ms),
            p50_ms=float(np.percentile(what_if_ms, 50)),
            p95_ms=float(np.percentile(what_if_ms, 95)),
            pitgate_llm_cost_usd=0.0,
        ),
    ]

    filtered_count = total_candidates - total_passed
    filter_rate = (filtered_count / total_candidates) if total_candidates else 0.0

    # Illustrative baseline: 2,000 input tokens + 400 output tokens per direct LLM symbol evaluation
    # at $3.00 / 1M input + $15.00 / 1M output ($0.012 / call).
    tokens_per_call = 2400.0
    cost_per_call_usd = (2000.0 * 3.0 + 400.0 * 15.0) / 1_000_000.0

    direct_calls_per_10k = 10_000.0
    funnel_forwarded_per_10k = direct_calls_per_10k * (1.0 - filter_rate)
    direct_cost_per_10k = direct_calls_per_10k * cost_per_call_usd
    funnel_downstream_cost_per_10k = funnel_forwarded_per_10k * cost_per_call_usd
    cost_reduction_pct = filter_rate * 100.0

    cost_stats = {
        "threshold": funnel_threshold,
        "total_candidates": float(total_candidates),
        "passed_candidates": float(total_passed),
        "filtered_candidates": float(filtered_count),
        "filter_rate_pct": filter_rate * 100.0,
        "tokens_per_call": tokens_per_call,
        "direct_tokens_per_10k": direct_calls_per_10k * tokens_per_call,
        "funnel_tokens_per_10k": funnel_forwarded_per_10k * tokens_per_call,
        "direct_cost_per_10k_usd": direct_cost_per_10k,
        "funnel_downstream_cost_per_10k_usd": funnel_downstream_cost_per_10k,
        "pitgate_runtime_llm_cost_usd": 0.0,
        "cost_reduction_pct": cost_reduction_pct,
    }
    return latency_rows, cost_stats


def _render_markdown(
    firewall_rows: list[FirewallScenarioRow],
    latency_rows: list[LatencyScenarioRow],
    cost_stats: dict[str, float],
    generated_at_utc: str,
) -> str:
    redteam_rows = [r for r in firewall_rows if r.expected == "REJECTED"]
    redteam_rejected = sum(1 for r in redteam_rows if r.actual == "REJECTED")
    redteam_pct = 100.0 * redteam_rejected / max(len(redteam_rows), 1)
    sandbox_row = next(r for r in firewall_rows if r.expected == "APPROVED")

    lines = [
        "# PitGate Benchmark Report",
        "",
        "> **Positioning:** PitGate is a **Deterministic Overfitting Firewall & Explainable Pre-LLM Middleware**.",
        "> It enforces strict Point-in-Time (`as_of_time`) causality, CPCV + PBO/DSR/calibration gates, and",
        "> fail-closed LightGBM + C++ Clustered SHAP pre-filtering with **0% runtime LLM cost**.",
        ">",
        "> **Synthetic Sandbox Notice:** The `planted_edge_sandbox` dataset is a **controlled synthetic validation sandbox**",
        "> used solely to verify end-to-end Firewall approval, calibration, and serving integrity. It makes **no claim of live-market alpha**.",
        "",
        f"- **Generated (UTC):** `{generated_at_utc}`",
        "- **Command:** `.venv/bin/python benchmarks/run_all.py` (offline, zero external API keys)",
        f"- **Red-Team Rejection Rate:** **{redteam_rejected}/{len(redteam_rows)} ({redteam_pct:.1f}%)**",
        f"- **Synthetic Sandbox Validation:** **{sandbox_row.actual}** (Holdout AUC `{sandbox_row.holdout_auc:.3f}`, PBO `{sandbox_row.pbo:.3f}`)",
        "",
        "## 1. Overfitting Firewall: Red-Team Rejection vs. Synthetic Sandbox Validation",
        "",
        "| Scenario | Category | Expected | Actual | PBO | DSR | BSS | ECE | Holdout AUC | Holdout Sharpe | Time (s) | Gate Note |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for r in firewall_rows:
        lines.append(
            f"| `{r.scenario}` | {r.category} | `{r.expected}` | **`{r.actual}`** | "
            f"{r.pbo:.3f} | {r.dsr:.3f} | {r.bss:.3f} | {r.ece:.3f} | "
            f"{r.holdout_auc:.3f} | {r.holdout_sharpe:.2f} | {r.elapsed_s:.2f} | `{r.primary_reason}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Pre-LLM Funnel Latency & Estimated LLM Cost Reduction",
            "",
            "| Operation | Iterations | p50 Latency (ms) | p95 Latency (ms) | PitGate Runtime LLM Cost |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for lr in latency_rows:
        lines.append(
            f"| {lr.operation} | {lr.iterations} | {lr.p50_ms:.2f} | {lr.p95_ms:.2f} | `${lr.pitgate_llm_cost_usd:.2f}` (0%) |"
        )

    lines.extend(
        [
            "",
            "### Estimated Downstream LLM Token & Cost Reduction (Per 10,000 Candidate Evaluations)",
            "",
            f"- **Measured Funnel Filter Rate (threshold `{cost_stats['threshold']:.2f}`):** "
            f"**{cost_stats['filter_rate_pct']:.1f}%** "
            f"(`{int(cost_stats['filtered_candidates'])}/{int(cost_stats['total_candidates'])}` candidates filtered before LLM invocation)",
            "- **Illustrative Direct-LLM Baseline:** 2,000 input + 400 output tokens/call "
            "at `$3.00/1M` input + `$15.00/1M` output (`$0.012`/call)",
            "",
            "| Architecture | LLM Calls / 10k Scans | Estimated LLM Tokens / 10k | Estimated Downstream LLM Cost / 10k | PitGate Middleware LLM Cost | Cost Reduction |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| Direct LLM (No Funnel) | 10,000 | {int(cost_stats['direct_tokens_per_10k']):,} | `${cost_stats['direct_cost_per_10k_usd']:.2f}` | N/A | 0.0% |",
            f"| PitGate Pre-LLM Funnel + LLM | {int(round(10_000 * (1.0 - cost_stats['filter_rate_pct'] / 100.0))):,} | "
            f"{int(round(cost_stats['funnel_tokens_per_10k'])):,} | `${cost_stats['funnel_downstream_cost_per_10k_usd']:.2f}` | "
            f"**`$0.00` (0%)** | **{cost_stats['cost_reduction_pct']:.1f}%** |",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with tempfile.TemporaryDirectory(prefix="pitgate_bench_") as tmp_dir:
        artifact_dir = Path(tmp_dir) / "approved_bundle"
        firewall_rows, planted_df = _run_firewall_benchmarks(artifact_dir)

        for row in firewall_rows:
            if row.actual != row.expected:
                raise RuntimeError(
                    f"Benchmark invariant failed for {row.scenario}: expected {row.expected}, got {row.actual}"
                )

        predictor = FunnelPredictor.from_artifact_dir(artifact_dir)
        latency_rows, cost_stats = _run_funnel_benchmarks(predictor, planted_df)

    markdown = _render_markdown(firewall_rows, latency_rows, cost_stats, generated_at)
    BENCHMARK_MD_PATH.write_text(markdown, encoding="utf-8")

    summary = {
        "benchmark_md": str(BENCHMARK_MD_PATH),
        "redteam_rejected": f"{sum(1 for r in firewall_rows if r.expected == 'REJECTED' and r.actual == 'REJECTED')}/{sum(1 for r in firewall_rows if r.expected == 'REJECTED')}",
        "sandbox_status": next(r.actual for r in firewall_rows if r.expected == "APPROVED"),
        "scan_shap_p50_ms": round(latency_rows[1].p50_ms, 2),
        "scan_shap_p95_ms": round(latency_rows[1].p95_ms, 2),
        "filter_rate_pct": round(cost_stats["filter_rate_pct"], 1),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
