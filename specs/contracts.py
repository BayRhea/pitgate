"""PitGate v0.1 Pydantic v2 data and API contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_utc_microseconds(value: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC (microsecond resolution)."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class BarRecord(BaseModel):
    """Canonical Point-in-Time OHLCV + funding bar record."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=32)
    event_time: datetime = Field(
        ...,
        description="Candle close timestamp in UTC (microsecond precision). Never open time.",
    )
    open: float = Field(..., gt=0.0)
    high: float = Field(..., gt=0.0)
    low: float = Field(..., gt=0.0)
    close: float = Field(..., gt=0.0)
    volume: float = Field(..., ge=0.0)
    funding_rate: float = Field(default=0.0)
    source: str = Field(default="sample", min_length=1, max_length=64)

    @field_validator("symbol")
    @classmethod
    def _normalize_symbol(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned:
            raise ValueError("symbol must not be empty")
        return cleaned

    @field_validator("event_time")
    @classmethod
    def _normalize_event_time(cls, v: datetime) -> datetime:
        return _ensure_utc_microseconds(v)

    @model_validator(mode="after")
    def _validate_ohlc(self) -> BarRecord:
        if self.high < max(self.open, self.close):
            raise ValueError("high must be >= max(open, close)")
        if self.low > min(self.open, self.close):
            raise ValueError("low must be <= min(open, close)")
        if self.high < self.low:
            raise ValueError("high must be >= low")
        return self


OPTIONAL_UNCERTAINTY_METRIC_FIELDS: tuple[str, ...] = (
    "n_effective_holdout",
    "ece_ci_95",
    "sharpe_se",
)


class FirewallMetrics(BaseModel):
    """Quantitative metrics evaluated against specs/audit_policy.yaml."""

    model_config = ConfigDict(extra="forbid")

    pbo: float = Field(..., ge=0.0, le=1.0)
    dsr: float = Field(..., ge=0.0, le=1.0)
    bss: float
    ece: float = Field(..., ge=0.0, le=1.0)
    spiegelhalter_z: float
    purge_ratio: float = Field(..., ge=0.0, le=1.0)
    avg_uniqueness: float = Field(..., ge=0.0, le=1.0)
    holdout_sharpe: float
    holdout_auc: float = Field(..., ge=0.0, le=1.0)
    n_effective_holdout: float | None = Field(default=None, ge=0.0)
    ece_ci_95: tuple[float, float] | None = Field(default=None)
    sharpe_se: float | None = Field(default=None, ge=0.0)

    @field_validator("ece_ci_95")
    @classmethod
    def _validate_ece_ci_95(
        cls, v: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        if v is None:
            return None
        lo, hi = float(v[0]), float(v[1])
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError("ece_ci_95 must satisfy 0.0 <= low <= high <= 1.0")
        return (lo, hi)


class AuditCertificate(BaseModel):
    """SHA-256 signed (EAS-compatible) Overfitting Firewall certificate."""

    model_config = ConfigDict(extra="forbid")

    certificate_version: str = Field(default="0.1")
    status: Literal["APPROVED", "REJECTED"]
    model_id: str = Field(..., min_length=1, max_length=128)
    feature_schema_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    policy_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    artifact_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    metrics: FirewallMetrics
    reasons: list[str] = Field(default_factory=list)
    issued_at_utc: datetime
    certificate_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")

    @field_validator("issued_at_utc")
    @classmethod
    def _normalize_issued_at(cls, v: datetime) -> datetime:
        return _ensure_utc_microseconds(v)


class ScanRequest(BaseModel):
    """Request payload for the Explainable Pre-LLM Funnel scan endpoint."""

    model_config = ConfigDict(extra="forbid")

    symbols: list[str] = Field(..., min_length=1)
    as_of_time: datetime
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    include_shap: bool = True
    include_what_if: bool = False

    @field_validator("symbols")
    @classmethod
    def _normalize_symbols(cls, v: list[str]) -> list[str]:
        normalized = [s.strip().upper() for s in v if s.strip()]
        if not normalized:
            raise ValueError("symbols must contain at least one non-empty symbol")
        return normalized

    @field_validator("as_of_time")
    @classmethod
    def _normalize_as_of_time(cls, v: datetime) -> datetime:
        return _ensure_utc_microseconds(v)


class ScanItem(BaseModel):
    """Per-asset calibrated funnel output with optional cluster SHAP & What-If thresholds."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=32)
    calibrated_score: float = Field(..., ge=0.0, le=1.0)
    passed_funnel: bool
    regime: str = Field(..., min_length=1, max_length=64)
    cluster_shap: dict[str, float] = Field(default_factory=dict)
    what_if_thresholds: dict[str, float] = Field(default_factory=dict)


class ScanResponse(BaseModel):
    """Response payload from the Explainable Pre-LLM Funnel scan endpoint."""

    model_config = ConfigDict(extra="forbid")

    as_of_time: datetime
    certificate_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    model_status: Literal["APPROVED"] = "APPROVED"
    passed_count: int = Field(..., ge=0)
    filtered_count: int = Field(..., ge=0)
    results: list[ScanItem]

    @field_validator("as_of_time")
    @classmethod
    def _normalize_as_of_time(cls, v: datetime) -> datetime:
        return _ensure_utc_microseconds(v)


class WhatIfRequest(BaseModel):
    """Request payload for [p05, p95]-bounded What-If fragility analysis."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=32)
    as_of_time: datetime
    overrides: dict[str, float] = Field(..., min_length=1)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("symbol")
    @classmethod
    def _normalize_symbol(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned:
            raise ValueError("symbol must not be empty")
        return cleaned

    @field_validator("as_of_time")
    @classmethod
    def _normalize_as_of_time(cls, v: datetime) -> datetime:
        return _ensure_utc_microseconds(v)


MAX_API_PREDICTION_RECORDS: int = 10_000


class PredictionRecord(BaseModel):
    """Single timestamped external prediction record for strategy-agnostic auditing."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=32)
    decision_time: str | datetime | None = Field(default=None)
    as_of_time: str | datetime | None = Field(default=None)
    exit_time: str | datetime | None = Field(default=None)
    horizon: str | int | float | None = Field(default=None)
    predicted_prob: float
    y_true: int | float
    net_return: float | None = Field(default=None)
    gross_return: float | None = Field(default=None)
    market_return: float | None = Field(default=None)
    cost_bps: float | None = Field(default=None, ge=0.0, le=10_000.0)

    @field_validator("symbol")
    @classmethod
    def _normalize_symbol(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned:
            raise ValueError("symbol must not be empty")
        return cleaned


class AuditPredictionsRequest(BaseModel):
    """Request payload for POST /v1/audit-predictions (bounded to 10,000 records)."""

    model_config = ConfigDict(extra="forbid")

    records: list[PredictionRecord] = Field(
        ..., min_length=1, max_length=MAX_API_PREDICTION_RECORDS
    )
    model_id: str = Field(default="external-predictions", min_length=1, max_length=128)
    n_trials: int = Field(default=1, ge=1, le=1_000_000)
    cost_bps: float = Field(default=15.0, ge=0.0, le=10_000.0)
    decision_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
