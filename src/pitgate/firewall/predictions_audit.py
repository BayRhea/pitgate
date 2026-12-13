"""Strategy-agnostic deterministic predictions auditor for external models & AI agents.

Audits timestamped prediction files (CSV/Parquet) or in-memory record sequences
without requiring access to the underlying model or strategy code.

Invariants:
- Zero LLM SDK imports, zero pickle/joblib.
- Fail-closed integrity checks: malformed/timezone-naive timestamps, `decision_time >= exit_time`,
  duplicate `(symbol, decision_time)`, out-of-range/NaN probabilities, non-binary `y_true`,
  non-finite returns, and `< 50` rows produce a signed `REJECTED` AuditCertificate.
- True per-symbol Lopez de Prado Average Uniqueness over `[decision_time, exit_time]`
  intervals (isolated strictly by `symbol`, sorted ascending by `decision_time`).
- Honest chronological CSCV-style PBO & purge ratio over purged time blocks (never hardcoded 0.0).
- Multiple-testing penalized DSR (`n_trials >= 1`).
- Canonical SHA-256 signature 100% compatible with `frontend/src/utils/canonicalSha256.ts`
  and `allow_nan=False` JSON serialization.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.firewall.gate import (
    _canonical_json,
    _serialize_certificate_payload,
    _sha256_text,
    evaluate_policy_gates,
    load_audit_policy,
    sign_audit_certificate,
)
from pitgate.firewall.metrics import (
    EPS,
    compute_brier_skill_score,
    compute_dsr,
    compute_ece,
    compute_ece_ci_95,
    compute_holdout_auc,
    compute_holdout_sharpe,
    compute_n_effective_holdout,
    compute_pbo,
    compute_portfolio_bar_returns,
    compute_sharpe_se,
    compute_spiegelhalter_z,
)
from specs.contracts import AuditCertificate, FirewallMetrics, PredictionRecord

MIN_PREDICTION_SAMPLES: int = 50
MAX_PREDICTION_COLUMNS: int = 32
MAX_PREDICTION_TRIALS: int = 100_000
_CSCV_THRESHOLD_OFFSETS: tuple[float, ...] = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)

SELF_REPORTED_N_TRIALS_DISCLAIMER: str = (
    "n_trials is self-reported by the caller and cannot be cryptographically verified "
    "from a single submitted prediction trace; under-reporting n_trials inflates DSR."
)

PREDICTIONS_AUDIT_SCHEMA_SHA256: str = _sha256_text(
    _canonical_json(
        {
            "audit_type": "external_predictions_v1",
            "required_concepts": [
                "symbol",
                "decision_time|as_of_time",
                "exit_time|horizon",
                "predicted_prob",
                "y_true",
                "net_return|gross_return|market_return",
            ],
        }
    )
)


class PredictionSchemaError(ValueError):
    """Raised when input file/schema cannot be loaded or lacks mandatory columns."""


def serialize_certificate_json(cert: AuditCertificate) -> str:
    """Serialize an AuditCertificate to strict canonical JSON (`allow_nan=False`)."""
    payload = _serialize_certificate_payload(cert, exclude_signature=False)
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def load_predictions_file(path: Path | str) -> pd.DataFrame:
    """Load timestamped predictions from a CSV or Parquet file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise PredictionSchemaError(f"Input file not found: {file_path}")
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(file_path)
        if suffix in (".parquet", ".pq"):
            return pd.read_parquet(file_path)
    except Exception as exc:
        raise PredictionSchemaError(f"Failed to read {file_path}: {exc}") from exc
    raise PredictionSchemaError(
        f"Unsupported input format '{suffix}'. Expected .csv or .parquet."
    )


def _records_to_dataframe(
    data: pd.DataFrame | Sequence[Mapping[str, Any] | PredictionRecord],
) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    rows: list[dict[str, Any]] = []
    for item in data:
        if isinstance(item, PredictionRecord):
            rows.append(item.model_dump(mode="python"))
        elif isinstance(item, Mapping):
            rows.append(dict(item))
        else:
            raise PredictionSchemaError(
                f"Unsupported prediction record type: {type(item).__name__}"
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _parse_tz_aware_timestamps(
    series: pd.Series,
    field_name: str,
) -> tuple[np.ndarray, list[str]]:
    """Parse a series into UTC microsecond int64 timestamps; fail-closed on naive/corrupt values."""
    n = len(series)
    out = np.zeros(n, dtype=np.int64)
    reasons: list[str] = []

    if isinstance(series.dtype, pd.DatetimeTZDtype):
        if series.isna().any():
            reasons.append(f"missing_or_malformed_timestamp:{field_name}")
            return out, reasons
        utc_s = series.dt.tz_convert("UTC").dt.as_unit("us")
        return utc_s.astype("int64").to_numpy(copy=True), reasons

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if series.isna().any():
            reasons.append(f"missing_or_malformed_timestamp:{field_name}")
        reasons.append(f"timestamp_not_timezone_aware:{field_name}")
        return out, reasons

    has_malformed = False
    has_naive = False
    for idx, val in enumerate(series.tolist()):
        if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
            has_malformed = True
            continue
        try:
            if isinstance(val, pd.Timestamp):
                ts = val
            elif isinstance(val, datetime):
                ts = pd.Timestamp(val)
            elif isinstance(val, str):
                text = val.strip()
                if not text:
                    has_malformed = True
                    continue
                ts = pd.Timestamp(text)
            else:
                has_malformed = True
                continue
        except Exception:
            has_malformed = True
            continue

        if pd.isna(ts):
            has_malformed = True
            continue
        if ts.tzinfo is None:
            has_naive = True
            continue
        ts_utc = ts.tz_convert("UTC")
        out[idx] = int(np.datetime64(ts_utc.tz_localize(None), "us").astype("int64"))

    if has_malformed:
        reasons.append(f"missing_or_malformed_timestamp:{field_name}")
    if has_naive:
        reasons.append(f"timestamp_not_timezone_aware:{field_name}")
    return out, reasons


def _parse_horizon_microseconds(series: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Parse horizon values (timedelta strings like '4h' or positive numeric seconds) to microseconds."""
    n = len(series)
    out = np.zeros(n, dtype=np.int64)
    reasons: list[str] = []
    has_invalid = False

    for idx, val in enumerate(series.tolist()):
        if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
            has_invalid = True
            continue
        try:
            if isinstance(val, (int, float, np.integer, np.floating)):
                sec = float(val)
                if not math.isfinite(sec) or sec <= 0.0:
                    has_invalid = True
                    continue
                out[idx] = int(round(sec * 1_000_000.0))
            elif isinstance(val, str):
                td = pd.Timedelta(val.strip())
                us = int(np.timedelta64(td, "us").astype("int64"))
                if us <= 0:
                    has_invalid = True
                    continue
                out[idx] = us
            elif isinstance(val, pd.Timedelta):
                us = int(np.timedelta64(val, "us").astype("int64"))
                if us <= 0:
                    has_invalid = True
                    continue
                out[idx] = us
            else:
                has_invalid = True
        except Exception:
            has_invalid = True

    if has_invalid:
        reasons.append("invalid_horizon")
    return out, reasons


def _compute_symbol_uniqueness_weights(
    symbols: np.ndarray,
    decision_us: np.ndarray,
    exit_us: np.ndarray,
) -> np.ndarray:
    """Compute exact Lopez de Prado time-weighted Average Uniqueness isolated per symbol."""
    n = len(symbols)
    weights = np.ones(n, dtype=np.float64)

    unique_symbols = pd.unique(symbols)
    for sym in unique_symbols:
        idx = np.flatnonzero(symbols == sym)
        if len(idx) <= 1:
            weights[idx] = 1.0
            continue

        d = decision_us[idx]
        e = exit_us[idx]
        bounds = np.unique(np.concatenate([d, e]))
        if len(bounds) < 2:
            weights[idx] = 1.0 / float(len(idx))
            continue

        start_pos = np.searchsorted(bounds, d)
        end_pos = np.searchsorted(bounds, e)

        diff = np.zeros(len(bounds), dtype=np.int64)
        np.add.at(diff, start_pos, 1)
        np.add.at(diff, end_pos, -1)
        conc = np.cumsum(diff[:-1])

        dt = (bounds[1:] - bounds[:-1]).astype(np.float64)
        inv_conc_dt = np.where(conc > 0, dt / np.maximum(conc, 1), 0.0)
        prefix = np.zeros(len(bounds), dtype=np.float64)
        prefix[1:] = np.cumsum(inv_conc_dt)

        durations = (e - d).astype(np.float64)
        sym_u = (prefix[end_pos] - prefix[start_pos]) / np.maximum(durations, 1.0)
        weights[idx] = np.clip(sym_u, 1e-6, 1.0)

    return weights


def _per_period_sharpe(bar_returns: np.ndarray) -> float:
    if len(bar_returns) < 2:
        return 0.0
    std = float(np.std(bar_returns, ddof=1))
    if std <= EPS:
        return 0.0
    return float(np.mean(bar_returns) / std)


def _compute_purged_cscv_pbo_and_purge(
    *,
    decision_us: np.ndarray,
    exit_us: np.ndarray,
    probs: np.ndarray,
    net_returns: np.ndarray,
    decision_threshold: float,
) -> tuple[float, float, float]:
    """Compute chronological purged CSCV PBO, mean purge ratio, and OOS trial SR variance."""
    unique_t = np.unique(decision_us)
    if len(unique_t) < 8:
        return 1.0, 1.0, 0.0

    n_blocks = 8 if len(unique_t) >= 32 else (6 if len(unique_t) >= 18 else 4)
    block_ts = np.array_split(unique_t, n_blocks)
    block_ranges: list[tuple[int, int]] = [
        (int(b[0]), int(b[-1])) for b in block_ts if len(b) > 0
    ]
    n_blocks = len(block_ranges)
    if n_blocks < 4 or n_blocks % 2 != 0:
        return 1.0, 1.0, 0.0

    half = n_blocks // 2
    block_ids = np.zeros(len(decision_us), dtype=np.int32)
    for b_idx, (b_start, b_end) in enumerate(block_ranges):
        mask = (decision_us >= b_start) & (decision_us <= b_end)
        block_ids[mask] = b_idx

    thresholds = np.clip(
        np.array([decision_threshold + d for d in _CSCV_THRESHOLD_OFFSETS], dtype=np.float64),
        0.05,
        0.95,
    )
    # Ensure unique sorted trial thresholds
    thresholds = np.unique(np.round(thresholds, 4))
    n_thresh = len(thresholds)

    combos = list(itertools.combinations(range(n_blocks), half))
    is_scores = np.zeros((len(combos), n_thresh), dtype=np.float64)
    oos_scores = np.zeros((len(combos), n_thresh), dtype=np.float64)
    purge_ratios: list[float] = []

    n_unique_t = len(unique_t)
    row_t_idx = np.searchsorted(unique_t, decision_us)
    # Precompute per-threshold strategy returns (N, n_thresh)
    strat_rets = (probs[:, None] >= thresholds[None, :]).astype(np.float64) * net_returns[:, None]

    for s_idx, is_block_tuple in enumerate(combos):
        is_set = set(is_block_tuple)
        oos_blocks = [b for b in range(n_blocks) if b not in is_set]

        is_mask = np.isin(block_ids, list(is_set))
        oos_mask = ~is_mask

        # Purge IS rows whose [decision_time, exit_time] overlaps any OOS block span
        overlap_mask = np.zeros(len(decision_us), dtype=bool)
        for ob in oos_blocks:
            ob_mask = block_ids == ob
            if not np.any(ob_mask):
                continue
            oos_start = int(np.min(decision_us[ob_mask]))
            oos_end = int(np.max(exit_us[ob_mask]))
            overlap_mask |= (decision_us <= oos_end) & (exit_us >= oos_start)

        is_raw_count = int(np.sum(is_mask))
        is_purged_mask = is_mask & (~overlap_mask)
        purged_count = is_raw_count - int(np.sum(is_purged_mask))
        purge_ratios.append(
            float(purged_count) / float(is_raw_count) if is_raw_count > 0 else 1.0
        )

        is_ti = row_t_idx[is_purged_mask]
        is_counts = np.bincount(is_ti, minlength=n_unique_t) if len(is_ti) >= 2 else None
        is_active = (is_counts > 0) if is_counts is not None else None

        oos_ti = row_t_idx[oos_mask]
        oos_counts = np.bincount(oos_ti, minlength=n_unique_t) if len(oos_ti) >= 2 else None
        oos_active = (oos_counts > 0) if oos_counts is not None else None

        for t_idx in range(n_thresh):
            if is_counts is not None and is_active is not None:
                is_sums = np.bincount(
                    is_ti,
                    weights=strat_rets[is_purged_mask, t_idx],
                    minlength=n_unique_t,
                )
                is_scores[s_idx, t_idx] = _per_period_sharpe(
                    is_sums[is_active] / is_counts[is_active]
                )
            else:
                is_scores[s_idx, t_idx] = 0.0

            if oos_counts is not None and oos_active is not None:
                oos_sums = np.bincount(
                    oos_ti,
                    weights=strat_rets[oos_mask, t_idx],
                    minlength=n_unique_t,
                )
                oos_scores[s_idx, t_idx] = _per_period_sharpe(
                    oos_sums[oos_active] / oos_counts[oos_active]
                )
            else:
                oos_scores[s_idx, t_idx] = 0.0

    pbo = compute_pbo(is_scores, oos_scores)
    mean_purge = float(np.clip(np.mean(purge_ratios), 0.0, 1.0)) if purge_ratios else 1.0
    sr_var = (
        float(np.var(np.mean(oos_scores, axis=0), ddof=1))
        if n_thresh > 1
        else 0.0
    )
    return pbo, mean_purge, sr_var


def _fail_closed_certificate(
    *,
    model_id: str,
    policy_sha256: str,
    artifact_sha256: str,
    reasons: list[str],
) -> AuditCertificate:
    metrics = FirewallMetrics(
        pbo=1.0,
        dsr=0.0,
        bss=-1.0,
        ece=1.0,
        spiegelhalter_z=0.0,
        purge_ratio=1.0,
        avg_uniqueness=0.0,
        holdout_sharpe=0.0,
        holdout_auc=0.5,
        n_effective_holdout=0.0,
        ece_ci_95=(1.0, 1.0),
        sharpe_se=None,
    )
    return sign_audit_certificate(
        status="REJECTED",
        model_id=model_id,
        feature_schema_sha256=PREDICTIONS_AUDIT_SCHEMA_SHA256,
        policy_sha256=policy_sha256,
        artifact_sha256=artifact_sha256,
        metrics=metrics,
        reasons=reasons,
    )


def compute_cross_sectional_k_eff(
    symbols: np.ndarray,
    decision_us: np.ndarray,
    net_returns: np.ndarray,
) -> dict[str, Any]:
    """Estimate cross-sectional mean pairwise correlation (`rho_mean`) and `K_eff`.

    For `K >= 2` assets with overlapping timestamps, computes the mean off-diagonal
    Pearson correlation `rho_mean` of per-bar returns and the effective independent
    asset count `K_eff = K / (1 + (K - 1) * max(rho_mean, 0))`.
    """
    unique_syms = sorted({str(s) for s in symbols.tolist() if str(s)})
    k_total = len(unique_syms)
    if k_total < 2 or len(decision_us) < 2:
        return {
            "n_symbols": k_total,
            "rho_mean": None,
            "k_effective": float(k_total),
            "cross_sectional_correlation_warning": None,
        }

    df_panel = pd.DataFrame(
        {
            "t": decision_us,
            "symbol": symbols.astype(str),
            "ret": net_returns.astype(np.float64),
        }
    )
    piv = df_panel.pivot_table(index="t", columns="symbol", values="ret", aggfunc="mean")
    # Keep symbols with >= 3 finite observations and non-zero variance
    valid_cols = [
        c
        for c in piv.columns
        if int(piv[c].notna().sum()) >= 3 and float(piv[c].std(ddof=1)) > EPS
    ]
    k_valid = len(valid_cols)
    if k_valid < 2:
        return {
            "n_symbols": k_total,
            "rho_mean": None,
            "k_effective": float(k_total),
            "cross_sectional_correlation_warning": None,
        }

    corr_mat = piv[valid_cols].corr(min_periods=3).to_numpy(dtype=np.float64)
    tri_idx = np.triu_indices(k_valid, k=1)
    off_diag = corr_mat[tri_idx]
    finite_off = off_diag[np.isfinite(off_diag)]
    if len(finite_off) == 0:
        return {
            "n_symbols": k_total,
            "rho_mean": None,
            "k_effective": float(k_total),
            "cross_sectional_correlation_warning": None,
        }

    rho_mean = float(np.clip(np.mean(finite_off), -1.0, 1.0))
    k_eff = float(k_valid) / (1.0 + float(k_valid - 1) * max(rho_mean, 0.0))
    warning: str | None = None
    if rho_mean > 0.25:
        warning = (
            f"Multi-asset cross-sectional correlation detected across {k_valid} symbols "
            f"(rho_mean={rho_mean:.4f}, K_eff={k_eff:.2f}/{k_valid}); effective independent "
            f"sample size is lower than raw pooled bar count."
        )

    return {
        "n_symbols": k_total,
        "rho_mean": round(rho_mean, 6),
        "k_effective": round(k_eff, 6),
        "cross_sectional_correlation_warning": warning,
    }


def compute_predictions_audit_advisories(
    data: pd.DataFrame | Sequence[Mapping[str, Any] | PredictionRecord],
    *,
    n_trials: int = 1,
    cost_bps: float = 15.0,
) -> dict[str, Any]:
    """Compute non-mutating statistical advisories (self-reported `n_trials` + `K_eff`)."""
    advisories: dict[str, Any] = {
        "self_reported_n_trials_disclaimer": SELF_REPORTED_N_TRIALS_DISCLAIMER,
        "n_trials_reported": int(n_trials),
        "n_symbols": 0,
        "rho_mean": None,
        "k_effective": 0.0,
        "cross_sectional_correlation_warning": None,
    }
    try:
        df = _records_to_dataframe(data)
    except Exception:
        return advisories
    if df.empty or "symbol" not in df.columns:
        return advisories

    cols = set(df.columns)
    if "decision_time" in cols and "as_of_time" in cols:
        dec_series = df["decision_time"].where(df["decision_time"].notna(), df["as_of_time"])
    elif "decision_time" in cols:
        dec_series = df["decision_time"]
    elif "as_of_time" in cols:
        dec_series = df["as_of_time"]
    else:
        return advisories

    decision_us, dec_reasons = _parse_tz_aware_timestamps(dec_series, "decision_time")
    if dec_reasons:
        return advisories

    raw_symbols = df["symbol"]
    if raw_symbols.isna().any():
        return advisories
    symbols = np.array([str(s).strip().upper() for s in raw_symbols.tolist()], dtype=object)

    net_series = (
        pd.to_numeric(df["net_return"], errors="coerce")
        if "net_return" in cols
        else pd.Series(np.nan, index=df.index, dtype=np.float64)
    )
    gross_col = (
        "gross_return"
        if "gross_return" in cols
        else ("market_return" if "market_return" in cols else None)
    )
    gross_series = (
        pd.to_numeric(df[gross_col], errors="coerce")
        if gross_col is not None
        else pd.Series(np.nan, index=df.index, dtype=np.float64)
    )
    if "cost_bps" in cols:
        row_cost_bps = pd.to_numeric(df["cost_bps"], errors="coerce").fillna(float(cost_bps))
    else:
        row_cost_bps = pd.Series(float(cost_bps), index=df.index, dtype=np.float64)
    net_returns = net_series.where(
        net_series.notna(), gross_series - (row_cost_bps / 10_000.0)
    ).to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(net_returns)):
        return advisories

    advisories.update(compute_cross_sectional_k_eff(symbols, decision_us, net_returns))
    return advisories


def audit_predictions(
    data: pd.DataFrame | Sequence[Mapping[str, Any] | PredictionRecord],
    *,
    model_id: str = "external-predictions",
    n_trials: int = 1,
    cost_bps: float = 15.0,
    decision_threshold: float = 0.50,
    policy_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> AuditCertificate:
    """Deterministically audit external timestamped predictions and sign an AuditCertificate."""
    if n_trials < 1 or n_trials > MAX_PREDICTION_TRIALS:
        raise PredictionSchemaError(
            f"n_trials must be in [1, {MAX_PREDICTION_TRIALS}]"
        )
    if not math.isfinite(cost_bps) or cost_bps < 0.0:
        raise PredictionSchemaError("cost_bps must be finite and >= 0.0")
    if not math.isfinite(decision_threshold) or not (0.0 <= decision_threshold <= 1.0):
        raise PredictionSchemaError("decision_threshold must be in [0.0, 1.0]")

    df = _records_to_dataframe(data)
    if df.empty:
        raise PredictionSchemaError("Predictions input is empty.")
    if len(df.columns) > MAX_PREDICTION_COLUMNS:
        raise PredictionSchemaError(
            f"Too many columns ({len(df.columns)} > {MAX_PREDICTION_COLUMNS})."
        )

    cols = set(df.columns)
    missing_concepts: list[str] = []
    if "symbol" not in cols:
        missing_concepts.append("symbol")
    if "decision_time" not in cols and "as_of_time" not in cols:
        missing_concepts.append("decision_time|as_of_time")
    if "exit_time" not in cols and "horizon" not in cols:
        missing_concepts.append("exit_time|horizon")
    if "predicted_prob" not in cols:
        missing_concepts.append("predicted_prob")
    if "y_true" not in cols:
        missing_concepts.append("y_true")
    if not ({"net_return", "gross_return", "market_return"} & cols):
        missing_concepts.append("net_return|gross_return|market_return")

    if missing_concepts:
        raise PredictionSchemaError(
            f"Missing mandatory columns: {', '.join(missing_concepts)}"
        )

    thresholds, policy_sha256 = load_audit_policy(policy_path)

    # Build deterministic dataset fingerprint for artifact_sha256
    fingerprint_payload = {
        "model_id": model_id,
        "n_rows": int(len(df)),
        "n_trials": int(n_trials),
        "cost_bps": float(cost_bps),
        "decision_threshold": float(decision_threshold),
        "columns": sorted(str(c) for c in df.columns),
    }
    artifact_sha256 = _sha256_text(_canonical_json(fingerprint_payload))

    integrity_reasons: list[str] = []

    if len(df) < MIN_PREDICTION_SAMPLES:
        integrity_reasons.append(
            f"insufficient_samples:{len(df)}<{MIN_PREDICTION_SAMPLES}"
        )

    # 1. Validate symbol
    raw_symbols = df["symbol"]
    if raw_symbols.isna().any():
        integrity_reasons.append("invalid_symbol")
        symbols = np.array([""] * len(df), dtype=object)
    else:
        cleaned_syms = [str(s).strip().upper() for s in raw_symbols.tolist()]
        if any(not s for s in cleaned_syms):
            integrity_reasons.append("invalid_symbol")
        symbols = np.array(cleaned_syms, dtype=object)

    # 2. Parse decision_time (coalesce decision_time, as_of_time)
    if "decision_time" in cols and "as_of_time" in cols:
        dec_series = df["decision_time"].where(df["decision_time"].notna(), df["as_of_time"])
    elif "decision_time" in cols:
        dec_series = df["decision_time"]
    else:
        dec_series = df["as_of_time"]

    decision_us, dec_reasons = _parse_tz_aware_timestamps(dec_series, "decision_time")
    integrity_reasons.extend(dec_reasons)

    # 3. Parse exit_time or derive from decision_time + horizon
    exit_us = np.zeros(len(df), dtype=np.int64)
    if "exit_time" in cols and df["exit_time"].notna().all():
        exit_us, exit_reasons = _parse_tz_aware_timestamps(df["exit_time"], "exit_time")
        integrity_reasons.extend(exit_reasons)
    elif "exit_time" in cols and "horizon" in cols:
        has_exit = df["exit_time"].notna().to_numpy(dtype=bool)
        if np.any(has_exit):
            sub_exit, exit_reasons = _parse_tz_aware_timestamps(
                df.loc[has_exit, "exit_time"], "exit_time"
            )
            integrity_reasons.extend(exit_reasons)
            exit_us[has_exit] = sub_exit
        if np.any(~has_exit):
            sub_h, h_reasons = _parse_horizon_microseconds(df.loc[~has_exit, "horizon"])
            integrity_reasons.extend(h_reasons)
            exit_us[~has_exit] = decision_us[~has_exit] + sub_h
    elif "horizon" in cols:
        h_us, h_reasons = _parse_horizon_microseconds(df["horizon"])
        integrity_reasons.extend(h_reasons)
        exit_us = decision_us + h_us
    else:
        _, exit_reasons = _parse_tz_aware_timestamps(df["exit_time"], "exit_time")
        integrity_reasons.extend(exit_reasons)

    # 4. Strict PIT causality: decision_time < exit_time & no duplicate (symbol, decision_time)
    if not dec_reasons and not any(
        r.startswith(("missing_or_malformed_timestamp:exit_time", "timestamp_not_timezone_aware:exit_time", "invalid_horizon"))
        for r in integrity_reasons
    ):
        if np.any(decision_us >= exit_us):
            integrity_reasons.append("decision_time_not_before_exit_time")

        pair_df = pd.DataFrame({"symbol": symbols, "t": decision_us})
        if pair_df.duplicated(subset=["symbol", "t"]).any():
            integrity_reasons.append("duplicate_symbol_decision_time")

    # 5. Validate predicted_prob in [0.0, 1.0] and finite
    try:
        probs = pd.to_numeric(df["predicted_prob"], errors="coerce").to_numpy(dtype=np.float64)
    except Exception:
        probs = np.full(len(df), np.nan, dtype=np.float64)
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        integrity_reasons.append("invalid_predicted_prob")

    # 6. Validate y_true strictly in {0, 1}
    try:
        y_raw = pd.to_numeric(df["y_true"], errors="coerce").to_numpy(dtype=np.float64)
    except Exception:
        y_raw = np.full(len(df), np.nan, dtype=np.float64)
    if not np.all(np.isfinite(y_raw)) or not np.all((y_raw == 0.0) | (y_raw == 1.0)):
        integrity_reasons.append("invalid_y_true")
    y_true = np.where(np.isfinite(y_raw), y_raw, 0.0).astype(np.int32)

    # 7. Resolve net_return without double-deducting cost_bps
    net_series = (
        pd.to_numeric(df["net_return"], errors="coerce")
        if "net_return" in cols
        else pd.Series(np.nan, index=df.index, dtype=np.float64)
    )
    gross_col = "gross_return" if "gross_return" in cols else (
        "market_return" if "market_return" in cols else None
    )
    gross_series = (
        pd.to_numeric(df[gross_col], errors="coerce")
        if gross_col is not None
        else pd.Series(np.nan, index=df.index, dtype=np.float64)
    )
    if "cost_bps" in cols:
        row_cost_bps = pd.to_numeric(df["cost_bps"], errors="coerce").fillna(float(cost_bps))
    else:
        row_cost_bps = pd.Series(float(cost_bps), index=df.index, dtype=np.float64)

    if (row_cost_bps < 0.0).any() or not np.all(np.isfinite(row_cost_bps.to_numpy(dtype=np.float64))):
        integrity_reasons.append("invalid_cost_bps")

    computed_net = gross_series - (row_cost_bps / 10_000.0)
    net_returns = net_series.where(net_series.notna(), computed_net).to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(net_returns)):
        integrity_reasons.append("invalid_return")

    # Fail-closed immediately on any PIT / data integrity violation
    if integrity_reasons:
        deduped_reasons = list(dict.fromkeys(integrity_reasons))
        cert = _fail_closed_certificate(
            model_id=model_id,
            policy_sha256=policy_sha256,
            artifact_sha256=artifact_sha256,
            reasons=deduped_reasons,
        )
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(serialize_certificate_json(cert), encoding="utf-8")
        return cert

    # Sort deterministically by (symbol, decision_time) for canonical hashing and per-symbol ops
    order = np.lexsort((decision_us, symbols.astype(str)))
    symbols = symbols[order]
    decision_us = decision_us[order]
    exit_us = exit_us[order]
    probs = probs[order]
    y_true = y_true[order]
    net_returns = net_returns[order]

    # Exact dataset digest over sorted canonical values
    row_digest_input = np.column_stack(
        [
            decision_us.astype(np.float64),
            exit_us.astype(np.float64),
            np.round(probs, 8),
            y_true.astype(np.float64),
            np.round(net_returns, 8),
        ]
    )
    fingerprint_payload["data_sha256"] = _sha256_text(
        row_digest_input.tobytes().hex() + "|" + ",".join(symbols.tolist())
    )
    artifact_sha256 = _sha256_text(_canonical_json(fingerprint_payload))

    decision_ts = pd.Series(pd.to_datetime(decision_us, unit="us", utc=True))

    # Per-symbol Lopez de Prado Average Uniqueness & effective independent sample size
    sample_weights = _compute_symbol_uniqueness_weights(symbols, decision_us, exit_us)
    avg_uniqueness = float(np.clip(np.mean(sample_weights), 0.0, 1.0))
    n_eff = compute_n_effective_holdout(
        holdout_sample_weights=sample_weights,
        n_samples=len(y_true),
        avg_uniqueness=avg_uniqueness,
    )

    # Portfolio bar returns & post-cost Holdout Sharpe / SE
    bar_returns, _ = compute_portfolio_bar_returns(
        probs=probs,
        net_returns=net_returns,
        event_times=decision_ts,
        decision_threshold=decision_threshold,
    )
    holdout_sharpe = compute_holdout_sharpe(
        probs=probs,
        net_returns=net_returns,
        event_times=decision_ts,
        decision_threshold=decision_threshold,
    )
    sharpe_se = compute_sharpe_se(
        annualized_sharpe=holdout_sharpe,
        event_times=decision_ts,
    )

    # Purged chronological CSCV PBO & purge ratio
    pbo, purge_ratio, trial_sr_var = _compute_purged_cscv_pbo_and_purge(
        decision_us=decision_us,
        exit_us=exit_us,
        probs=probs,
        net_returns=net_returns,
        decision_threshold=decision_threshold,
    )

    # Multiple-testing penalized DSR (Bailey & Lopez de Prado, 2014)
    t_len = len(bar_returns)
    null_sr_var = 1.0 / float(max(t_len - 1, 1))
    effective_sr_var = max(trial_sr_var, null_sr_var) if n_trials > 1 else 0.0
    dsr = compute_dsr(
        bar_returns,
        n_trials=int(n_trials),
        sr_variance=effective_sr_var if n_trials > 1 else None,
    )

    # Calibration & discrimination metrics
    bss = compute_brier_skill_score(y_true, probs)
    ece = compute_ece(y_true, probs, n_bins=10)
    ece_ci = compute_ece_ci_95(
        y_true,
        probs,
        n_effective=n_eff,
        n_bins=10,
        n_boot=400,
        seed=42,
    )
    spiegelhalter_z = compute_spiegelhalter_z(y_true, probs)
    holdout_auc = compute_holdout_auc(y_true, probs)

    metrics = FirewallMetrics(
        pbo=round(float(pbo), 6),
        dsr=round(float(dsr), 6),
        bss=round(float(bss), 6),
        ece=round(float(ece), 6),
        spiegelhalter_z=round(float(spiegelhalter_z), 6),
        purge_ratio=round(float(np.clip(purge_ratio, 0.0, 1.0)), 6),
        avg_uniqueness=round(float(avg_uniqueness), 6),
        holdout_sharpe=round(float(holdout_sharpe), 6),
        holdout_auc=round(float(holdout_auc), 6),
        n_effective_holdout=round(float(n_eff), 6) if n_eff is not None else None,
        ece_ci_95=ece_ci,
        sharpe_se=sharpe_se,
    )

    reasons = evaluate_policy_gates(
        metrics=metrics,
        thresholds=thresholds,
        causality_passed=True,
    )
    status = "APPROVED" if len(reasons) == 0 else "REJECTED"

    certificate = sign_audit_certificate(
        status=status,
        model_id=model_id,
        feature_schema_sha256=PREDICTIONS_AUDIT_SCHEMA_SHA256,
        policy_sha256=policy_sha256,
        artifact_sha256=artifact_sha256,
        metrics=metrics,
        reasons=reasons,
    )

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(serialize_certificate_json(certificate), encoding="utf-8")

    return certificate


def audit_predictions_file(
    input_path: Path | str,
    *,
    output_path: Path | str | None = None,
    model_id: str | None = None,
    n_trials: int = 1,
    cost_bps: float = 15.0,
    decision_threshold: float = 0.50,
    policy_path: Path | str | None = None,
) -> AuditCertificate:
    """Load a CSV/Parquet predictions file and run deterministic strategy-agnostic audit."""
    file_path = Path(input_path)
    df = load_predictions_file(file_path)
    resolved_model_id = model_id if model_id else file_path.stem
    return audit_predictions(
        df,
        model_id=resolved_model_id,
        n_trials=n_trials,
        cost_bps=cost_bps,
        decision_threshold=decision_threshold,
        policy_path=policy_path,
        output_path=output_path,
    )
