"""Pure JSON-serializable probability calibrators (Beta / Platt) and uncertainty gate.

Rules enforced:
- Zero pickle/joblib usage; all state serializes to pure JSON.
- Fit strictly on development/OOF predictions; never touches locked Holdout.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

EPS: float = 1e-6


def _clip_probs(probs: np.ndarray, eps: float = EPS) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    return np.clip(arr, eps, 1.0 - eps)


@dataclass
class UncertaintyGateResult:
    """Output of applying the calibrated uncertainty gate."""

    calibrated_probs: np.ndarray
    passed_gate: np.ndarray
    is_uncertain: np.ndarray
    decision_threshold: float
    uncertainty_margin: float


class ProbabilityCalibrator:
    """Pure JSON-serializable Beta or Platt probability calibrator with uncertainty gate."""

    def __init__(
        self,
        method: Literal["beta", "platt"] = "beta",
        uncertainty_margin: float = 0.0,
        l2_reg: float = 1e-4,
    ) -> None:
        if method not in ("beta", "platt"):
            raise ValueError(f"Unsupported calibration method: {method}")
        if not (0.0 <= uncertainty_margin < 0.45):
            raise ValueError("uncertainty_margin must be within [0.0, 0.45)")
        if l2_reg < 0.0:
            raise ValueError("l2_reg must be >= 0.0")

        self.method: Literal["beta", "platt"] = method
        self.uncertainty_margin: float = float(uncertainty_margin)
        self.l2_reg: float = float(l2_reg)

        # Fitted parameters (identity defaults before fit)
        self.a: float = 1.0
        self.b: float = -1.0 if method == "beta" else 0.0
        self.c: float = 0.0
        self.is_fitted: bool = False

    def fit(
        self,
        raw_probs: np.ndarray,
        y_true: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> ProbabilityCalibrator:
        """Fit calibration parameters strictly on OOF/training predictions."""
        p = _clip_probs(raw_probs)
        y = np.asarray(y_true, dtype=np.float64)
        if len(p) != len(y) or len(p) == 0:
            raise ValueError("raw_probs and y_true must be non-empty and same length.")

        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            w_sum = float(np.sum(w))
            w = w / w_sum if w_sum > 0.0 else np.full(len(y), 1.0 / len(y))
        else:
            w = np.full(len(y), 1.0 / len(y), dtype=np.float64)

        if self.method == "beta":
            log_p = np.log(p)
            log_1mp = np.log(1.0 - p)

            def loss_beta(theta: np.ndarray) -> float:
                a, b, c = float(theta[0]), float(theta[1]), float(theta[2])
                z = a * log_p + b * log_1mp + c
                q = np.clip(expit(z), EPS, 1.0 - EPS)
                nll = -float(np.sum(w * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q))))
                reg = self.l2_reg * ((a - 1.0) ** 2 + (b + 1.0) ** 2 + c**2)
                return nll + reg

            res = minimize(
                loss_beta,
                x0=np.array([1.0, -1.0, 0.0], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.0, 20.0), (-20.0, 0.0), (-10.0, 10.0)],
            )
            self.a = float(res.x[0])
            self.b = float(res.x[1])
            self.c = float(res.x[2])
        else:
            logits = np.log(p / (1.0 - p))

            def loss_platt(theta: np.ndarray) -> float:
                a, b = float(theta[0]), float(theta[1])
                z = a * logits + b
                q = np.clip(expit(z), EPS, 1.0 - EPS)
                nll = -float(np.sum(w * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q))))
                reg = self.l2_reg * ((a - 1.0) ** 2 + b**2)
                return nll + reg

            res = minimize(
                loss_platt,
                x0=np.array([1.0, 0.0], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.0, 20.0), (-10.0, 10.0)],
            )
            self.a = float(res.x[0])
            self.b = float(res.x[1])
            self.c = 0.0

        self.is_fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        """Transform raw model probabilities into calibrated probabilities in [0, 1]."""
        p = _clip_probs(raw_probs)
        if not self.is_fitted:
            return p.astype(np.float64)

        if self.method == "beta":
            z = self.a * np.log(p) + self.b * np.log(1.0 - p) + self.c
        else:
            logits = np.log(p / (1.0 - p))
            z = self.a * logits + self.b

        return np.clip(expit(z), 0.0, 1.0).astype(np.float64)

    def apply_uncertainty_gate(
        self,
        raw_probs: np.ndarray,
        decision_threshold: float = 0.50,
    ) -> UncertaintyGateResult:
        """Calibrate probabilities and apply the uncertainty abstention band."""
        cal = self.predict_proba(raw_probs)
        lower = max(0.0, decision_threshold - self.uncertainty_margin)
        upper = min(1.0, decision_threshold + self.uncertainty_margin)
        is_uncertain = (cal > lower) & (cal < upper) if self.uncertainty_margin > 0.0 else np.zeros(len(cal), dtype=bool)
        passed_gate = (cal >= upper) & (~is_uncertain)
        return UncertaintyGateResult(
            calibrated_probs=cal,
            passed_gate=passed_gate,
            is_uncertain=is_uncertain,
            decision_threshold=float(decision_threshold),
            uncertainty_margin=float(self.uncertainty_margin),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrator state to a pure JSON-compatible dictionary."""
        return {
            "method": self.method,
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "uncertainty_margin": self.uncertainty_margin,
            "l2_reg": self.l2_reg,
            "eps": EPS,
            "is_fitted": self.is_fitted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbabilityCalibrator:
        """Reconstruct a ProbabilityCalibrator from a pure JSON dictionary."""
        obj = cls(
            method=data["method"],
            uncertainty_margin=float(data.get("uncertainty_margin", 0.0)),
            l2_reg=float(data.get("l2_reg", 1e-4)),
        )
        obj.a = float(data["a"])
        obj.b = float(data["b"])
        obj.c = float(data.get("c", 0.0))
        obj.is_fitted = bool(data.get("is_fitted", True))
        return obj

    def to_json(self) -> str:
        """Serialize calibrator state to canonical pure JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    @classmethod
    def from_json(cls, payload: str) -> ProbabilityCalibrator:
        """Deserialize calibrator state from pure JSON."""
        return cls.from_dict(json.loads(payload))
