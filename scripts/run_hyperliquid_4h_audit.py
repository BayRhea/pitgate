"""Real-market 4h Hyperliquid Overfitting Firewall audit runner.

Supports:
- `--live-fetch` (default): fetches 5 perpetual pairs (BTC, ETH, SOL, ARB, AVAX)
  at 4h interval (~833 days / up to 5,000 closed candles per pair) + causal
  funding history, caches the normalized Parquet under `artifacts/real_market_audit/`,
  and records dataset SHA-256 and dropped unclosed live bar counts.
- `--input-parquet PATH`: offline mode using a pre-fetched/Colab-exported Parquet file.

Runs 4 transparent experiments on the exact same dataset and writes
`audit_summary.json` without hiding or cherry-picking results:
  1. Future-leaking feature (expected: REJECTED via causality canary)
  2. Global full-sample scaler (expected: REJECTED via causality canary)
  3. Over-optimized causal noise (expected: REJECTED via statistical firewall gates)
  4. Honest causal LightGBM model (full metrics, uncertainty intervals, threshold breakdown)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from pitgate.core.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
    compute_features,
)
from pitgate.firewall.gate import (
    load_audit_policy,
    run_firewall_audit,
    verify_certificate_signature,
)
from pitgate.pit_store.adapters import HyperliquidAdapter, ParquetSampleAdapter
from specs.contracts import FirewallMetrics

DEFAULT_SYMBOLS: tuple[str, ...] = ("BTC", "ETH", "SOL", "ARB", "AVAX")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _feature_fn_future_leak(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Deliberate look-ahead feature: injects next-bar close return into `ret_1`."""
    feat = compute_features(raw_df).copy()
    work = raw_df[["symbol", "event_time", "close"]].copy()
    work["event_time"] = pd.to_datetime(work["event_time"], utc=True).dt.as_unit("us")
    work = work.sort_values(["symbol", "event_time"], kind="mergesort")
    next_close = work.groupby("symbol", sort=False)["close"].shift(-1)
    future_ret = ((next_close / work["close"]) - 1.0).fillna(0.0)
    feat.loc[work.index, "ret_1"] = future_ret.to_numpy(dtype=np.float32)
    return feat


def _feature_fn_global_scaler(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Deliberate global full-sample z-score scaler (classic train/test leakage)."""
    feat = compute_features(raw_df).copy()
    for col in FEATURE_NAMES:
        vals = feat[col].to_numpy(dtype=np.float64, copy=True)
        finite = vals[np.isfinite(vals)]
        if len(finite) >= 2:
            mean = float(np.mean(finite))
            std = float(np.std(finite, ddof=0))
            if std > 1e-12:
                vals = (vals - mean) / std
                feat[col] = vals.astype(np.float32)
    return feat


def _feature_fn_causal_noise(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal pure-noise features derived solely from (symbol, event_time).

    Invariant to future OHLCV corruption (passes causality canary) so that
    rejection comes strictly from statistical overfitting gates.
    """
    feat = compute_features(raw_df).copy()
    ts_us = (
        pd.to_datetime(feat["event_time"], utc=True)
        .dt.as_unit("us")
        .astype("int64")
        .to_numpy()
    )
    syms = feat["symbol"].astype(str).to_numpy()
    n = len(feat)
    n_feats = len(FEATURE_NAMES)
    noise_mat = np.empty((n, n_feats), dtype=np.float32)
    for i in range(n):
        seed_bytes = hashlib.blake2b(
            f"{syms[i]}:{int(ts_us[i])}".encode("utf-8"), digest_size=8
        ).digest()
        row_seed = int.from_bytes(seed_bytes, "little")
        row_rng = np.random.default_rng(row_seed)
        noise_mat[i] = row_rng.standard_normal(n_feats).astype(np.float32)

    for j, col in enumerate(FEATURE_NAMES):
        feat[col] = noise_mat[:, j]
    return feat


def _build_threshold_sensitivity(
    metrics: FirewallMetrics,
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    """Build transparent per-gate pass/fail and margin breakdown against audit_policy.yaml."""
    checks: list[tuple[str, float, str, float]] = [
        ("pbo", metrics.pbo, "<=", thresholds["pbo_max"]),
        ("dsr", metrics.dsr, ">=", thresholds["dsr_min"]),
        ("bss", metrics.bss, ">=", thresholds["bss_min"]),
        ("ece", metrics.ece, "<=", thresholds["ece_max"]),
        ("abs_spiegelhalter_z", abs(metrics.spiegelhalter_z), "<=", thresholds["abs_z_max"]),
        ("purge_ratio", metrics.purge_ratio, "<=", thresholds["purge_max"]),
        ("avg_uniqueness", metrics.avg_uniqueness, ">=", thresholds["uniqueness_min"]),
        ("holdout_sharpe", metrics.holdout_sharpe, ">=", thresholds["holdout_sharpe_min"]),
        ("holdout_auc", metrics.holdout_auc, ">=", thresholds["holdout_auc_min"]),
    ]
    breakdown: list[dict[str, Any]] = []
    for name, value, op, limit in checks:
        if op == "<=":
            passed = bool(value <= limit)
            margin = float(limit - value)
        else:
            passed = bool(value >= limit)
            margin = float(value - limit)
        breakdown.append(
            {
                "metric": name,
                "value": round(float(value), 6),
                "op": op,
                "threshold": round(float(limit), 6),
                "passed": passed,
                "margin": round(margin, 6),
            }
        )
    return breakdown


def _summarize_experiment(
    *,
    name: str,
    description: str,
    expected_status: str | None,
    result: Any,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    cert = result.certificate
    m = cert.metrics
    return {
        "experiment": name,
        "description": description,
        "expected_status": expected_status,
        "status": cert.status,
        "causality_passed": bool(result.causality_passed),
        "signature_valid": bool(verify_certificate_signature(cert)),
        "certificate_sha256": cert.certificate_sha256,
        "reasons": list(cert.reasons),
        "metrics": m.model_dump(mode="json"),
        "uncertainty": {
            "n_effective_holdout": m.n_effective_holdout,
            "ece_ci_95": list(m.ece_ci_95) if m.ece_ci_95 is not None else None,
            "sharpe_se": m.sharpe_se,
        },
        "threshold_sensitivity": _build_threshold_sensitivity(m, thresholds),
        "certificate_path": str(result.certificate_path) if result.certificate_path else None,
    }


def _load_dataset(
    *,
    input_parquet: Path | None,
    output_dir: Path,
    symbols: list[str],
    interval: str,
    days: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if input_parquet is not None:
        adapter = ParquetSampleAdapter(input_parquet)
        df = adapter.fetch_bars(symbols=symbols, interval=interval)
        if df.empty:
            # Fallback to all symbols present in the parquet if requested list didn't match
            df = adapter.fetch_bars(symbols=[], interval=interval)
        parquet_path = input_parquet.resolve()
        dataset_meta = {
            "mode": "input_parquet",
            "parquet_path": str(parquet_path),
            "dataset_sha256": _sha256_file(parquet_path),
            "dropped_unclosed_total": 0,
            "dropped_unclosed_by_symbol": {},
        }
    else:
        now_utc = datetime.now(timezone.utc)
        start_utc = now_utc - timedelta(days=days)
        symbol_cache_dir = output_dir / "symbol_cache"
        symbol_cache_dir.mkdir(parents=True, exist_ok=True)
        adapter = HyperliquidAdapter(
            reference_time=now_utc,
            max_retries=6,
            backoff_base_seconds=2.0,
            request_delay_s=0.35,
        )

        symbol_frames: list[pd.DataFrame] = []
        dropped_by_symbol: dict[str, int] = {}
        fetched_any = False

        for sym in symbols:
            coin = sym.strip().upper()
            sym_parquet = symbol_cache_dir / f"{coin}_{interval}.parquet"
            sym_meta_path = symbol_cache_dir / f"{coin}_{interval}.meta.json"

            if sym_parquet.exists() and sym_meta_path.exists():
                sym_df = pd.read_parquet(sym_parquet)
                sym_meta = json.loads(sym_meta_path.read_text(encoding="utf-8"))
                dropped_by_symbol[coin] = int(sym_meta.get("dropped_unclosed", 0))
                if not sym_df.empty:
                    symbol_frames.append(sym_df)
                continue

            if fetched_any:
                time.sleep(1.0)
            sym_df = adapter.fetch_bars(
                symbols=[coin],
                start_time=start_utc,
                end_time=now_utc,
                interval=interval,
            )
            fetched_any = True
            dropped_cnt = int(adapter.last_dropped_unclosed_by_symbol.get(coin, 0))
            dropped_by_symbol[coin] = dropped_cnt
            if sym_df.empty:
                raise RuntimeError(f"Hyperliquid live fetch returned zero closed bars for {coin}.")
            sym_df.to_parquet(sym_parquet, index=False)
            sym_meta_path.write_text(
                json.dumps(
                    {
                        "symbol": coin,
                        "interval": interval,
                        "days": days,
                        "row_count": int(len(sym_df)),
                        "dropped_unclosed": dropped_cnt,
                        "fetched_at_utc": now_utc.isoformat(),
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            symbol_frames.append(sym_df)

        if not symbol_frames:
            raise RuntimeError("Hyperliquid live fetch returned zero closed bars.")
        df = pd.concat(symbol_frames, ignore_index=True)
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True).dt.as_unit("us")
        df = df.sort_values(["symbol", "event_time"], kind="mergesort").reset_index(drop=True)

        cache_path = output_dir / f"hyperliquid_{interval}_bars.parquet"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        dataset_meta = {
            "mode": "live_fetch",
            "parquet_path": str(cache_path.resolve()),
            "dataset_sha256": _sha256_file(cache_path),
            "dropped_unclosed_total": int(sum(dropped_by_symbol.values())),
            "dropped_unclosed_by_symbol": dropped_by_symbol,
        }

    if df.empty:
        raise RuntimeError("Loaded dataset is empty.")

    ts = pd.to_datetime(df["event_time"], utc=True).dt.as_unit("us")
    per_symbol_counts = {
        str(sym): int(cnt)
        for sym, cnt in df.groupby("symbol", sort=True).size().items()
    }
    dataset_meta.update(
        {
            "interval": interval,
            "row_count": int(len(df)),
            "symbols": sorted(per_symbol_counts.keys()),
            "bars_per_symbol": per_symbol_counts,
            "start_utc": ts.min().isoformat(),
            "end_utc": ts.max().isoformat(),
        }
    )
    return df, dataset_meta


def run_audit_suite(
    *,
    raw_df: pd.DataFrame,
    dataset_meta: dict[str, Any],
    output_dir: Path,
    n_splits: int = 10,
    n_test_splits: int = 2,
    num_boost_round: int = 120,
    early_stopping_rounds: int = 20,
    max_holding_bars: int = 2,
    pt_mult: float = 2.0,
    sl_mult: float = 2.0,
    cost_bps: float = 15.0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds, policy_sha256 = load_audit_policy()

    common_kwargs: dict[str, Any] = {
        "n_splits": n_splits,
        "n_test_splits": n_test_splits,
        "num_boost_round": num_boost_round,
        "early_stopping_rounds": early_stopping_rounds,
        "max_holding_bars": max_holding_bars,
        "pt_mult": pt_mult,
        "sl_mult": sl_mult,
        "cost_bps": cost_bps,
        "feature_names": FEATURE_NAMES,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
    }

    overfit_trials = [
        {"num_leaves": 31, "min_child_samples": 10, "learning_rate": 0.12},
        {"num_leaves": 63, "min_child_samples": 5, "learning_rate": 0.15},
        {"num_leaves": 63, "min_child_samples": 8, "learning_rate": 0.20},
        {"num_leaves": 15, "min_child_samples": 5, "learning_rate": 0.18},
        {"num_leaves": 45, "min_child_samples": 6, "learning_rate": 0.10},
        {"num_leaves": 31, "min_child_samples": 5, "learning_rate": 0.25},
    ]

    experiments: list[dict[str, Any]] = []

    res1 = run_firewall_audit(
        raw_df,
        model_id="hl4h-exp1-future-leak",
        output_dir=output_dir / "exp1_future_leakage",
        feature_fn=_feature_fn_future_leak,
        **common_kwargs,
    )
    experiments.append(
        _summarize_experiment(
            name="exp1_future_leakage",
            description="Future-peeking return feature injected into ret_1",
            expected_status="REJECTED",
            result=res1,
            thresholds=thresholds,
        )
    )

    res2 = run_firewall_audit(
        raw_df,
        model_id="hl4h-exp2-global-scaler",
        output_dir=output_dir / "exp2_global_scaler",
        feature_fn=_feature_fn_global_scaler,
        **common_kwargs,
    )
    experiments.append(
        _summarize_experiment(
            name="exp2_global_scaler",
            description="Global full-sample z-score scaling across all bars",
            expected_status="REJECTED",
            result=res2,
            thresholds=thresholds,
        )
    )

    res3 = run_firewall_audit(
        raw_df,
        model_id="hl4h-exp3-overoptimized-noise",
        output_dir=output_dir / "exp3_overoptimized_noise",
        feature_fn=_feature_fn_causal_noise,
        trial_configs=overfit_trials,
        **common_kwargs,
    )
    experiments.append(
        _summarize_experiment(
            name="exp3_overoptimized_noise",
            description="Causal pure-noise features with aggressive multi-trial LightGBM search",
            expected_status="REJECTED",
            result=res3,
            thresholds=thresholds,
        )
    )

    res4 = run_firewall_audit(
        raw_df,
        model_id="hl4h-exp4-honest-causal",
        output_dir=output_dir / "exp4_honest_causal",
        feature_fn=compute_features,
        **common_kwargs,
    )
    experiments.append(
        _summarize_experiment(
            name="exp4_honest_causal",
            description="Honest strictly causal PitGate features + Purged CPCV + Beta calibration",
            expected_status=None,
            result=res4,
            thresholds=thresholds,
        )
    )

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_sha256": policy_sha256,
        "policy_thresholds": thresholds,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "dataset": dataset_meta,
        "experiments": experiments,
    }

    summary_path = output_dir / "audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PitGate 4-experiment Overfitting Firewall audit on Hyperliquid 4h bars."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--live-fetch",
        action="store_true",
        default=True,
        help="Fetch live 4h bars + funding from Hyperliquid public API (default).",
    )
    mode_group.add_argument(
        "--input-parquet",
        type=Path,
        default=None,
        help="Offline mode: load bars from a local/Colab Parquet file instead of live API.",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default=",".join(DEFAULT_SYMBOLS),
        help="Comma-separated perp symbols (default: BTC,ETH,SOL,ARB,AVAX).",
    )
    parser.add_argument("--interval", type=str, default="4h")
    parser.add_argument("--days", type=int, default=833)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/real_market_audit"),
    )
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--n-test-splits", type=int, default=2)
    parser.add_argument("--num-boost-round", type=int, default=120)
    parser.add_argument("--early-stopping-rounds", type=int, default=20)
    parser.add_argument("--max-holding-bars", type=int, default=2)
    parser.add_argument("--pt-mult", type=float, default=2.0)
    parser.add_argument("--sl-mult", type=float, default=2.0)
    parser.add_argument("--cost-bps", type=float, default=15.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    df, dataset_meta = _load_dataset(
        input_parquet=args.input_parquet,
        output_dir=args.output_dir,
        symbols=symbols,
        interval=args.interval,
        days=args.days,
    )
    summary = run_audit_suite(
        raw_df=df,
        dataset_meta=dataset_meta,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        n_test_splits=args.n_test_splits,
        num_boost_round=args.num_boost_round,
        early_stopping_rounds=args.early_stopping_rounds,
        max_holding_bars=args.max_holding_bars,
        pt_mult=args.pt_mult,
        sl_mult=args.sl_mult,
        cost_bps=args.cost_bps,
    )
    for exp in summary["experiments"]:
        print(
            f"[{exp['experiment']}] status={exp['status']} "
            f"causality={exp['causality_passed']} sig={exp['signature_valid']} "
            f"auc={exp['metrics']['holdout_auc']} pbo={exp['metrics']['pbo']} "
            f"dsr={exp['metrics']['dsr']} ece={exp['metrics']['ece']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
