"""Explainable Pre-LLM Funnel predictor with fail-closed certificate verification,
native C++ LightGBM Clustered SHAP, and [p05, p95]-bounded What-If analysis.

Rules enforced:
- Fail-closed loader: ONLY loads `APPROVED` bundles whose `certificate_sha256`,
  `artifact_sha256` (manifest of `model.txt` + `bundle.json`), and
  `feature_schema_sha256` match. Any mismatch or `REJECTED` status raises `ValueError`.
- Zero `pickle`/`joblib`, zero external LLM SDKs, zero Python `shap` dependency.
- Strict Point-in-Time (`as_of_time` mandatory): both `PITStore` and `DataFrame` inputs
  reject `None`/`NaT` and enforce `event_time <= as_of_time` BEFORE `compute_features`.
- Native C++ SHAP via `booster.predict(..., pred_contrib=True)` validated against
  `booster.predict(..., raw_score=True)` (`atol=1e-5`) and aggregated into 4 economic clusters.
- Bounded What-If: rejects unknown feature keys (`ValueError`), clamps valid overrides
  strictly to dev `[p05, p95]`, and finds closest single-feature `[p05, p95]` flip thresholds.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.core.features import (
    ECONOMIC_CLUSTERS,
    FEATURE_CLUSTERS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
    REQUIRED_INPUT_COLUMNS,
    compute_features,
)
from pitgate.firewall.calibrator import ProbabilityCalibrator
from pitgate.firewall.gate import verify_certificate_signature
from pitgate.pit_store.store import PITStore
from specs.contracts import (
    AuditCertificate,
    ScanItem,
    ScanRequest,
    ScanResponse,
    WhatIfRequest,
)

_FEATURE_NAME_SET: frozenset[str] = frozenset(FEATURE_NAMES)
_FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
_SHAP_ATOL: float = 1e-5


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _require_utc_as_of_time(as_of_time: datetime | pd.Timestamp | str | None) -> pd.Timestamp:
    """Validate and normalize mandatory `as_of_time` to timezone-aware UTC microseconds."""
    if as_of_time is None:
        raise ValueError("as_of_time is mandatory and cannot be None.")
    try:
        ts = pd.Timestamp(as_of_time)
    except Exception as exc:
        raise ValueError(f"Invalid as_of_time value: {as_of_time!r}") from exc
    if pd.isna(ts):
        raise ValueError("as_of_time is mandatory and cannot be NaT.")
    if ts.tzinfo is None:
        ts = ts.tz_localize(timezone.utc)
    else:
        ts = ts.tz_convert(timezone.utc)
    return ts.as_unit("us")


class WhatIfResult(BaseModel):
    """Structured result for [p05, p95]-bounded What-If fragility analysis."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=32)
    as_of_time: datetime
    certificate_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    threshold: float = Field(..., ge=0.0, le=1.0)
    regime: str = Field(..., min_length=1, max_length=64)
    base_score: float = Field(..., ge=0.0, le=1.0)
    new_score: float = Field(..., ge=0.0, le=1.0)
    score_delta: float
    base_passed_funnel: bool
    new_passed_funnel: bool
    decision_flipped: bool
    original_overrides: dict[str, float]
    clamped_overrides: dict[str, float]
    was_clamped: dict[str, bool]
    base_cluster_shap: dict[str, float]
    new_cluster_shap: dict[str, float]
    flip_thresholds: dict[str, float] = Field(default_factory=dict)


class FunnelPredictor:
    """Fail-closed Pre-LLM Funnel predictor backed by an APPROVED LightGBM + JSON bundle."""

    def __init__(
        self,
        *,
        certificate: AuditCertificate,
        booster: lgb.Booster,
        calibrator: ProbabilityCalibrator,
        feature_quantiles_p05_p95: dict[str, dict[str, float]],
        bundle_metadata: dict[str, Any],
    ) -> None:
        if certificate.status != "APPROVED":
            raise ValueError(
                f"Refusing to initialize FunnelPredictor with status={certificate.status!r}."
            )
        if not verify_certificate_signature(certificate):
            raise ValueError("AuditCertificate signature (certificate_sha256) verification failed.")
        if certificate.feature_schema_sha256 != FEATURE_SCHEMA_SHA256:
            raise ValueError(
                "AuditCertificate feature_schema_sha256 does not match runtime feature schema."
            )

        self.certificate: AuditCertificate = certificate
        self.booster: lgb.Booster = booster
        self.calibrator: ProbabilityCalibrator = calibrator
        self.feature_quantiles_p05_p95: dict[str, dict[str, float]] = feature_quantiles_p05_p95
        self.bundle_metadata: dict[str, Any] = bundle_metadata
        self.default_threshold: float = float(bundle_metadata.get("decision_threshold", 0.5))

    @classmethod
    def from_artifact_dir(cls, artifact_dir: Path | str) -> FunnelPredictor:
        """Fail-closed loader for an architecture-independent APPROVED PitGate bundle.

        Verifies:
        1. `audit_certificate.json` parses cleanly and `status == "APPROVED"`.
        2. `certificate_sha256` matches canonical unsigned JSON signature.
        3. `feature_schema_sha256` matches across certificate, `bundle.json`, and runtime.
        4. `model.txt` and `bundle.json` exist and their SHA-256 manifest matches `artifact_sha256`.
        5. All 24 feature names and `[p05, p95]` quantiles are present and valid.
        """
        root = Path(artifact_dir)
        cert_path = root / "audit_certificate.json"
        if not cert_path.is_file():
            raise ValueError(f"Missing audit_certificate.json in {root}")

        try:
            cert_raw = json.loads(cert_path.read_text(encoding="utf-8"))
            certificate = AuditCertificate.model_validate(cert_raw)
        except Exception as exc:
            raise ValueError(f"Invalid audit_certificate.json in {root}: {exc}") from exc

        if certificate.status != "APPROVED":
            raise ValueError(
                f"Fail-closed rejection: certificate status is {certificate.status!r} "
                f"(reasons={certificate.reasons})."
            )

        if not verify_certificate_signature(certificate):
            raise ValueError(
                "Fail-closed rejection: certificate_sha256 signature verification failed."
            )

        if certificate.feature_schema_sha256 != FEATURE_SCHEMA_SHA256:
            raise ValueError(
                "Fail-closed rejection: certificate feature_schema_sha256 mismatch "
                f"({certificate.feature_schema_sha256} != {FEATURE_SCHEMA_SHA256})."
            )

        bundle_path = root / "bundle.json"
        model_path = root / "model.txt"
        if not bundle_path.is_file():
            raise ValueError(f"Fail-closed rejection: missing bundle.json in {root}")
        if not model_path.is_file():
            raise ValueError(f"Fail-closed rejection: missing model.txt in {root}")

        bundle_bytes = bundle_path.read_bytes()
        model_bytes = model_path.read_bytes()

        artifact_manifest = {
            "bundle.json": _sha256_bytes(bundle_bytes),
            "model.txt": _sha256_bytes(model_bytes),
        }
        computed_artifact_sha256 = _sha256_text(_canonical_json(artifact_manifest))
        if computed_artifact_sha256 != certificate.artifact_sha256:
            raise ValueError(
                "Fail-closed rejection: artifact_sha256 mismatch "
                f"({computed_artifact_sha256} != {certificate.artifact_sha256})."
            )

        try:
            bundle = json.loads(bundle_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Fail-closed rejection: corrupt bundle.json: {exc}") from exc

        if not isinstance(bundle, dict):
            raise ValueError("Fail-closed rejection: bundle.json must be a JSON object.")

        if bundle.get("feature_schema_sha256") != FEATURE_SCHEMA_SHA256:
            raise ValueError(
                "Fail-closed rejection: bundle.json feature_schema_sha256 mismatch."
            )

        if bundle.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError(
                "Fail-closed rejection: bundle.json feature_names do not match canonical schema."
            )

        if bundle.get("model_id") != certificate.model_id:
            raise ValueError(
                "Fail-closed rejection: bundle.json model_id does not match certificate."
            )

        if bundle.get("policy_sha256") != certificate.policy_sha256:
            raise ValueError(
                "Fail-closed rejection: bundle.json policy_sha256 does not match certificate."
            )

        raw_quantiles = bundle.get("feature_quantiles_p05_p95")
        if not isinstance(raw_quantiles, dict):
            raise ValueError(
                "Fail-closed rejection: bundle.json missing feature_quantiles_p05_p95."
            )
        quantiles: dict[str, dict[str, float]] = {}
        for feat in FEATURE_NAMES:
            q = raw_quantiles.get(feat)
            if not isinstance(q, dict) or "p05" not in q or "p95" not in q:
                raise ValueError(
                    f"Fail-closed rejection: missing [p05, p95] quantiles for feature {feat!r}."
                )
            p05 = float(q["p05"])
            p95 = float(q["p95"])
            if not (math.isfinite(p05) and math.isfinite(p95)) or p05 > p95:
                raise ValueError(
                    f"Fail-closed rejection: invalid [p05, p95] bounds for {feat!r}: [{p05}, {p95}]."
                )
            quantiles[feat] = {"p05": p05, "p95": p95}

        if "calibrator" not in bundle or not isinstance(bundle["calibrator"], dict):
            raise ValueError("Fail-closed rejection: bundle.json missing calibrator dictionary.")

        calibrator = ProbabilityCalibrator.from_dict(bundle["calibrator"])
        booster = lgb.Booster(model_file=str(model_path))

        if booster.num_feature() != len(FEATURE_NAMES):
            raise ValueError(
                f"Fail-closed rejection: model.txt expects {booster.num_feature()} features, "
                f"expected {len(FEATURE_NAMES)}."
            )

        return cls(
            certificate=certificate,
            booster=booster,
            calibrator=calibrator,
            feature_quantiles_p05_p95=quantiles,
            bundle_metadata=bundle,
        )

    def _load_pit_bars(
        self,
        data: PITStore | pd.DataFrame,
        symbols: list[str],
        as_of_time: datetime | pd.Timestamp | str | None,
    ) -> tuple[pd.DataFrame, pd.Timestamp]:
        """Load strictly Point-in-Time bars (`event_time <= as_of_time`) prior to feature computation."""
        as_of_ts = _require_utc_as_of_time(as_of_time)
        clean_symbols = [s.strip().upper() for s in symbols if s and s.strip()]
        if not clean_symbols:
            raise ValueError("symbols must contain at least one non-empty symbol.")

        if isinstance(data, PITStore):
            pit_df = data.query(as_of_time=as_of_ts, symbols=clean_symbols)
        elif isinstance(data, pd.DataFrame):
            missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in data.columns]
            if missing:
                raise ValueError(f"Input DataFrame missing required columns: {missing}")

            work = data.loc[:, list(REQUIRED_INPUT_COLUMNS)].copy()
            work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()
            work["event_time"] = pd.to_datetime(work["event_time"], utc=True).dt.as_unit("us")

            # Strict PIT filter BEFORE compute_features
            mask = (work["event_time"] <= as_of_ts) & work["symbol"].isin(set(clean_symbols))
            pit_df = work.loc[mask].sort_values(
                ["symbol", "event_time"], kind="mergesort"
            ).reset_index(drop=True)
        else:
            raise TypeError(
                f"data must be a PITStore or pandas.DataFrame, got {type(data).__name__}."
            )

        if not pit_df.empty and (pit_df["event_time"] > as_of_ts).any():
            raise RuntimeError("PIT invariant violated: bar with event_time > as_of_time detected.")

        return pit_df, as_of_ts

    def _extract_latest_symbol_rows(
        self,
        data: PITStore | pd.DataFrame,
        symbols: list[str],
        as_of_time: datetime | pd.Timestamp | str | None,
    ) -> tuple[pd.DataFrame, np.ndarray, pd.Timestamp]:
        """Compute strictly causal PIT features and return the latest valid row per requested symbol."""
        pit_bars, as_of_ts = self._load_pit_bars(data=data, symbols=symbols, as_of_time=as_of_time)
        if pit_bars.empty:
            raise ValueError(
                f"No Point-in-Time bars available at or before {as_of_ts.isoformat()} "
                f"for symbols={symbols}."
            )

        feat_df = compute_features(pit_bars)

        rows: list[pd.Series] = []
        for sym in symbols:
            sym_u = sym.strip().upper()
            sym_rows = feat_df.loc[feat_df["symbol"] == sym_u]
            if sym_rows.empty:
                raise ValueError(
                    f"No Point-in-Time bars found for symbol {sym_u!r} at or before {as_of_ts.isoformat()}."
                )
            latest = sym_rows.sort_values("event_time", kind="mergesort").iloc[-1]
            feat_vals = latest.loc[list(FEATURE_NAMES)].to_numpy(dtype=np.float32, copy=False)
            if not np.all(np.isfinite(feat_vals)):
                raise ValueError(
                    f"Insufficient Point-in-Time warm-up history for symbol {sym_u!r} "
                    f"at {as_of_ts.isoformat()} (non-finite feature values)."
                )
            rows.append(latest)

        latest_df = pd.DataFrame(rows).reset_index(drop=True)
        X = latest_df.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float32, copy=True)
        return latest_df, X, as_of_ts

    def _compute_cluster_shap_batch(
        self,
        X: np.ndarray,
        atol: float = _SHAP_ATOL,
    ) -> tuple[list[dict[str, float]], np.ndarray, np.ndarray]:
        """Compute native C++ LightGBM SHAP (`pred_contrib=True`) and aggregate to 4 economic clusters.

        Validates `sum(feature_contribs) + bias == raw_margin` against `raw_score=True`
        within `atol=1e-5` for every row.
        """
        X_f32 = np.asarray(X, dtype=np.float32)
        if X_f32.ndim == 1:
            X_f32 = X_f32.reshape(1, -1)

        contribs = np.asarray(self.booster.predict(X_f32, pred_contrib=True), dtype=np.float64)
        raw_margins = np.asarray(self.booster.predict(X_f32, raw_score=True), dtype=np.float64).reshape(-1)

        if contribs.shape != (X_f32.shape[0], len(FEATURE_NAMES) + 1):
            raise RuntimeError(
                f"Unexpected pred_contrib shape {contribs.shape}; "
                f"expected {(X_f32.shape[0], len(FEATURE_NAMES) + 1)}."
            )

        reconstructed = np.sum(contribs, axis=1)
        if not np.allclose(reconstructed, raw_margins, rtol=0.0, atol=atol):
            max_err = float(np.max(np.abs(reconstructed - raw_margins)))
            raise RuntimeError(
                f"C++ SHAP additivity check failed: max |sum(contrib)+bias - raw_margin| = {max_err:.3e} > {atol:.1e}."
            )

        biases = contribs[:, -1]
        cluster_rows: list[dict[str, float]] = []
        for row_idx in range(X_f32.shape[0]):
            agg: dict[str, float] = {cluster: 0.0 for cluster in ECONOMIC_CLUSTERS}
            for feat_idx, feat_name in enumerate(FEATURE_NAMES):
                cluster = FEATURE_CLUSTERS[feat_name]
                agg[cluster] += float(contribs[row_idx, feat_idx])
            cluster_rows.append(agg)

        return cluster_rows, biases, raw_margins

    def _predict_calibrated(
        self,
        X: np.ndarray,
        threshold: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run LightGBM raw probabilities through the pure-JSON calibrator + uncertainty gate."""
        X_f32 = np.asarray(X, dtype=np.float32)
        if X_f32.ndim == 1:
            X_f32 = X_f32.reshape(1, -1)
        raw_probs = np.asarray(self.booster.predict(X_f32), dtype=np.float64).reshape(-1)
        gate_res = self.calibrator.apply_uncertainty_gate(
            raw_probs,
            decision_threshold=float(threshold),
        )
        return gate_res.calibrated_probs, gate_res.passed_gate

    def _find_flip_thresholds(
        self,
        x_row: np.ndarray,
        *,
        base_passed: bool,
        threshold: float,
        grid_points: int = 41,
        bisect_steps: int = 10,
    ) -> dict[str, float]:
        """Find closest single-feature values within `[p05, p95]` that flip `passed_funnel`."""
        base_vec = np.asarray(x_row, dtype=np.float32).reshape(-1)

        candidate_indices: list[int] = []
        candidate_grids: list[np.ndarray] = []
        candidate_x0: list[float] = []
        candidate_spans: list[float] = []

        for idx, feat_name in enumerate(FEATURE_NAMES):
            bounds = self.feature_quantiles_p05_p95[feat_name]
            p05 = bounds["p05"]
            p95 = bounds["p95"]
            span = p95 - p05
            if span <= 0.0:
                continue
            x0_clamped = float(np.clip(float(base_vec[idx]), p05, p95))
            grid = np.unique(
                np.concatenate(
                    [
                        np.linspace(p05, p95, num=grid_points, dtype=np.float64),
                        np.array([x0_clamped], dtype=np.float64),
                    ]
                )
            )
            candidate_indices.append(idx)
            candidate_grids.append(grid)
            candidate_x0.append(x0_clamped)
            candidate_spans.append(span)

        if not candidate_indices:
            return {}

        total_evals = sum(len(g) for g in candidate_grids)
        X_batch = np.repeat(base_vec.reshape(1, -1), total_evals, axis=0)
        slices: list[tuple[int, int]] = []
        cursor = 0
        for idx, grid in zip(candidate_indices, candidate_grids):
            end = cursor + len(grid)
            X_batch[cursor:end, idx] = grid.astype(np.float32)
            slices.append((cursor, end))
            cursor = end

        _, batch_passed = self._predict_calibrated(X_batch, threshold=threshold)

        flips_with_dist: list[tuple[float, str, float]] = []
        for idx, grid, x0_clamped, span, (start, end) in zip(
            candidate_indices, candidate_grids, candidate_x0, candidate_spans, slices
        ):
            feat_name = FEATURE_NAMES[idx]
            bounds = self.feature_quantiles_p05_p95[feat_name]
            p05, p95 = bounds["p05"], bounds["p95"]

            passed_slice = batch_passed[start:end]
            flip_positions = np.flatnonzero(passed_slice != base_passed)
            if len(flip_positions) == 0:
                continue

            dists = np.abs(grid[flip_positions] - x0_clamped)
            best_pos = int(flip_positions[int(np.argmin(dists))])
            v_flip = float(grid[best_pos])

            # Locate adjacent non-flipping bracket toward x0_clamped for bisection refinement
            v_same: float | None = None
            if v_flip > x0_clamped and best_pos > 0 and passed_slice[best_pos - 1] == base_passed:
                v_same = float(grid[best_pos - 1])
            elif (
                v_flip < x0_clamped
                and best_pos + 1 < len(grid)
                and passed_slice[best_pos + 1] == base_passed
            ):
                v_same = float(grid[best_pos + 1])

            if v_same is not None:
                probe = base_vec.copy()
                lo_same = v_same
                hi_flip = v_flip
                for _ in range(bisect_steps):
                    mid = 0.5 * (lo_same + hi_flip)
                    probe[idx] = np.float32(mid)
                    _, mid_passed = self._predict_calibrated(probe, threshold=threshold)
                    if bool(mid_passed[0]) != base_passed:
                        hi_flip = mid
                    else:
                        lo_same = mid
                v_flip = float(np.clip(hi_flip, p05, p95))

            # Final verification in float32 within [p05, p95]
            verify_vec = base_vec.copy()
            v_flip = float(np.clip(v_flip, p05, p95))
            verify_vec[idx] = np.float32(v_flip)
            _, verify_passed = self._predict_calibrated(verify_vec, threshold=threshold)
            if bool(verify_passed[0]) != base_passed:
                norm_dist = abs(v_flip - x0_clamped) / span
                flips_with_dist.append((norm_dist, feat_name, v_flip))

        flips_with_dist.sort(key=lambda item: (item[0], item[1]))
        return {name: val for _, name, val in flips_with_dist}

    def scan(
        self,
        request: ScanRequest,
        data: PITStore | pd.DataFrame,
    ) -> ScanResponse:
        """Run calibrated Point-in-Time funnel scan matching `specs/contracts.ScanResponse`."""
        if not isinstance(request, ScanRequest):
            request = ScanRequest.model_validate(request)

        latest_df, X, as_of_ts = self._extract_latest_symbol_rows(
            data=data,
            symbols=request.symbols,
            as_of_time=request.as_of_time,
        )

        calibrated_probs, passed_gate = self._predict_calibrated(X, threshold=request.threshold)

        cluster_shaps: list[dict[str, float]] = [{} for _ in range(len(latest_df))]
        if request.include_shap:
            cluster_shaps, _, _ = self._compute_cluster_shap_batch(X, atol=_SHAP_ATOL)

        items: list[ScanItem] = []
        passed_count = 0
        for row_idx in range(len(latest_df)):
            sym = str(latest_df.loc[row_idx, "symbol"])
            regime = str(latest_df.loc[row_idx, "regime"])
            score = float(np.clip(calibrated_probs[row_idx], 0.0, 1.0))
            passed = bool(passed_gate[row_idx])
            if passed:
                passed_count += 1

            what_if_map: dict[str, float] = {}
            if request.include_what_if:
                what_if_map = self._find_flip_thresholds(
                    X[row_idx],
                    base_passed=passed,
                    threshold=request.threshold,
                )

            items.append(
                ScanItem(
                    symbol=sym,
                    calibrated_score=score,
                    passed_funnel=passed,
                    regime=regime,
                    cluster_shap=cluster_shaps[row_idx] if request.include_shap else {},
                    what_if_thresholds=what_if_map,
                )
            )

        filtered_count = len(items) - passed_count
        return ScanResponse(
            as_of_time=as_of_ts.to_pydatetime(),
            certificate_sha256=self.certificate.certificate_sha256,
            model_status="APPROVED",
            passed_count=passed_count,
            filtered_count=filtered_count,
            results=items,
        )

    def what_if(
        self,
        request: WhatIfRequest,
        data: PITStore | pd.DataFrame,
        *,
        include_flip_thresholds: bool = True,
    ) -> WhatIfResult:
        """Evaluate `[p05, p95]`-clamped feature overrides and single-feature flip thresholds."""
        if not isinstance(request, WhatIfRequest):
            request = WhatIfRequest.model_validate(request)

        unknown_keys = sorted(k for k in request.overrides if k not in _FEATURE_NAME_SET)
        if unknown_keys:
            raise ValueError(
                f"Unknown feature override key(s) outside the 24 canonical features: {unknown_keys}"
            )

        latest_df, X_base, as_of_ts = self._extract_latest_symbol_rows(
            data=data,
            symbols=[request.symbol],
            as_of_time=request.as_of_time,
        )

        X_mod = X_base.copy()
        original_overrides: dict[str, float] = {}
        clamped_overrides: dict[str, float] = {}
        was_clamped: dict[str, bool] = {}

        for feat_name, raw_val in request.overrides.items():
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Override value for {feat_name!r} must be finite, got {raw_val!r}.")
            bounds = self.feature_quantiles_p05_p95[feat_name]
            p05, p95 = bounds["p05"], bounds["p95"]
            clamped = float(np.clip(val, p05, p95))
            original_overrides[feat_name] = val
            clamped_overrides[feat_name] = clamped
            was_clamped[feat_name] = clamped != val
            X_mod[0, _FEATURE_INDEX[feat_name]] = np.float32(clamped)

        X_pair = np.vstack([X_base, X_mod])
        cal_probs, passed_flags = self._predict_calibrated(X_pair, threshold=request.threshold)
        cluster_shaps, _, _ = self._compute_cluster_shap_batch(X_pair, atol=_SHAP_ATOL)

        base_score = float(np.clip(cal_probs[0], 0.0, 1.0))
        new_score = float(np.clip(cal_probs[1], 0.0, 1.0))
        base_passed = bool(passed_flags[0])
        new_passed = bool(passed_flags[1])

        flip_thresholds: dict[str, float] = {}
        if include_flip_thresholds:
            flip_thresholds = self._find_flip_thresholds(
                X_base[0],
                base_passed=base_passed,
                threshold=request.threshold,
            )

        return WhatIfResult(
            symbol=str(latest_df.loc[0, "symbol"]),
            as_of_time=as_of_ts.to_pydatetime(),
            certificate_sha256=self.certificate.certificate_sha256,
            threshold=float(request.threshold),
            regime=str(latest_df.loc[0, "regime"]),
            base_score=base_score,
            new_score=new_score,
            score_delta=float(new_score - base_score),
            base_passed_funnel=base_passed,
            new_passed_funnel=new_passed,
            decision_flipped=(base_passed != new_passed),
            original_overrides=original_overrides,
            clamped_overrides=clamped_overrides,
            was_clamped=was_clamped,
            base_cluster_shap=cluster_shaps[0],
            new_cluster_shap=cluster_shaps[1],
            flip_thresholds=flip_thresholds,
        )
