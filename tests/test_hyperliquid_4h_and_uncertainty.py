"""Tests for Task 6A: Hyperliquid 4h unclosed-candle guard, uncertainty metrics,
and backward-compatible canonical SHA-256 certificate signing.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from pitgate.core.labeling import generate_planted_edge_dataset
from pitgate.firewall.gate import (
    _canonical_json,
    run_firewall_audit,
    sign_audit_certificate,
    verify_certificate_signature,
)
from pitgate.firewall.metrics import (
    compute_ece_ci_95,
    compute_n_effective_holdout,
    compute_sharpe_se,
)
from pitgate.pit_store.adapters import HyperliquidAdapter
from specs.contracts import AuditCertificate, FirewallMetrics


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1_000)


def test_hyperliquid_drops_unclosed_live_candles_and_paginates_funding() -> None:
    """Unclosed candles (T > reference_time) must be dropped while closed bars are kept."""
    ref_time = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    closed_1 = ref_time - timedelta(hours=8)
    closed_2 = ref_time - timedelta(hours=4)
    closed_3 = ref_time  # exact boundary <= reference_time: closed
    unclosed_live = ref_time + timedelta(hours=4)  # future close_time: unclosed

    attempts: dict[str, int] = {"funding_btc": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        req_type = payload.get("type")

        if req_type == "candleSnapshot":
            coin = payload["req"]["coin"]
            assert payload["req"]["interval"] == "4h"
            candles = [
                {
                    "t": _ms(closed_1 - timedelta(hours=4)),
                    "T": _ms(closed_1),
                    "o": "100.0",
                    "h": "105.0",
                    "l": "98.0",
                    "c": "102.0",
                    "v": "500.0",
                },
                {
                    "t": _ms(closed_2 - timedelta(hours=4)),
                    "T": _ms(closed_2),
                    "o": "102.0",
                    "h": "106.0",
                    "l": "101.0",
                    "c": "104.0",
                    "v": "600.0",
                },
                {
                    "t": _ms(closed_3 - timedelta(hours=4)),
                    "T": _ms(closed_3),
                    "o": "104.0",
                    "h": "108.0",
                    "l": "103.0",
                    "c": "107.0",
                    "v": "700.0",
                },
                # 5001st unclosed live bar
                {
                    "t": _ms(ref_time),
                    "T": _ms(unclosed_live),
                    "o": "107.0",
                    "h": "109.0",
                    "l": "106.0",
                    "c": "108.5",
                    "v": "120.0",
                },
            ]
            if coin == "ETH":
                # Simulate a second unclosed bar to check per-symbol accounting
                candles.append(
                    {
                        "t": _ms(unclosed_live),
                        "T": _ms(unclosed_live + timedelta(hours=4)),
                        "o": "108.5",
                        "h": "110.0",
                        "l": "108.0",
                        "c": "109.0",
                        "v": "10.0",
                    }
                )
            return httpx.Response(200, json=candles)

        if req_type == "fundingHistory":
            coin = payload["coin"]
            start_ms = payload["startTime"]
            if coin == "BTC":
                attempts["funding_btc"] += 1
                # Transient 429 on first attempt to verify retry/backoff
                if attempts["funding_btc"] == 1:
                    return httpx.Response(429, json={"error": "rate_limited"})
                if start_ms <= _ms(closed_1):
                    return httpx.Response(
                        200,
                        json=[
                            {"time": _ms(closed_1), "fundingRate": "0.0001"},
                        ],
                    )
                if start_ms <= _ms(closed_2):
                    return httpx.Response(
                        200,
                        json=[
                            {"time": _ms(closed_2), "fundingRate": "0.00025"},
                        ],
                    )
                return httpx.Response(200, json=[])
            # Non-advancing timestamp guard test for ETH
            return httpx.Response(
                200,
                json=[{"time": _ms(closed_1 - timedelta(hours=1)), "fundingRate": "0.0003"}],
            )

        return httpx.Response(400, json={"error": "unexpected"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        adapter = HyperliquidAdapter(
            client=client,
            reference_time=ref_time,
            max_retries=3,
            backoff_base_seconds=0.0,
        )
        df = adapter.fetch_bars(
            symbols=["BTC", "ETH"],
            start_time=closed_1 - timedelta(hours=4),
            end_time=unclosed_live,
            interval="4h",
        )

    assert len(df) == 6  # 3 closed BTC + 3 closed ETH
    assert adapter.last_dropped_unclosed_count == 3
    assert adapter.last_dropped_unclosed_by_symbol == {"BTC": 1, "ETH": 2}
    assert df["event_time"].dt.tz is not None
    assert (df["event_time"] <= pd.Timestamp(ref_time).as_unit("us")).all()

    btc_df = df[df["symbol"] == "BTC"].reset_index(drop=True)
    assert btc_df["funding_rate"].tolist() == pytest.approx([0.0001, 0.00025, 0.00025])


def test_uncertainty_metrics_accuracy_and_holdout_span_sensitivity() -> None:
    """Verify n_effective_holdout, ece_ci_95, and sharpe_se formulas and short/long spans."""
    weights = np.array([0.5, 0.5, 0.25, 0.75, 1.0], dtype=np.float64)
    n_eff = compute_n_effective_holdout(weights, n_samples=5, avg_uniqueness=0.6)
    assert n_eff == pytest.approx(3.0)

    # Lower clamp to 1.0 when sum of weights < 1.0
    tiny_weights = np.array([0.1, 0.1, 0.1], dtype=np.float64)
    assert compute_n_effective_holdout(tiny_weights, n_samples=3, avg_uniqueness=0.1) == pytest.approx(1.0)

    # Deterministic ECE 95% CI and narrower width at larger n_effective
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, size=400)
    y_prob = np.clip(0.25 + 0.5 * y_true + rng.normal(0.0, 0.12, size=400), 0.01, 0.99)
    ci_short_a = compute_ece_ci_95(y_true, y_prob, n_effective=30.0, n_boot=400, seed=42)
    ci_short_b = compute_ece_ci_95(y_true, y_prob, n_effective=30.0, n_boot=400, seed=42)
    ci_long = compute_ece_ci_95(y_true, y_prob, n_effective=350.0, n_boot=400, seed=42)

    assert ci_short_a is not None and ci_short_b is not None and ci_long is not None
    assert ci_short_a == ci_short_b  # deterministic
    assert 0.0 <= ci_short_a[0] <= ci_short_a[1] <= 1.0
    assert 0.0 <= ci_long[0] <= ci_long[1] <= 1.0
    assert (ci_long[1] - ci_long[0]) < (ci_short_a[1] - ci_short_a[0])

    # Sharpe SE formula: sqrt((1 + 0.5 * SR^2) / T_years)
    sr = 1.6
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    short_times = pd.date_range(start, periods=181, freq="4h", tz="UTC")  # 30 days
    long_times = pd.date_range(start, periods=4381, freq="4h", tz="UTC")  # 730 days (2 years)

    se_short = compute_sharpe_se(sr, short_times)
    se_long = compute_sharpe_se(sr, long_times)
    assert se_short is not None and se_long is not None
    expected_long = math.sqrt((1.0 + 0.5 * sr * sr) / 2.0)
    assert se_long == pytest.approx(expected_long, abs=1e-5)
    assert se_short > se_long * 4.0

    # Safe None when T_years <= 0 or single timestamp
    assert compute_sharpe_se(sr, pd.Series([start])) is None
    assert compute_sharpe_se(sr, pd.Series([start, start])) is None


def test_legacy_certificate_backward_compatibility_and_new_certificate_signing(
    tmp_path: Path,
) -> None:
    """Legacy certificates without uncertainty fields verify; new ones include & sign all 3."""
    legacy_unsigned = {
        "artifact_sha256": "a" * 64,
        "certificate_version": "0.1",
        "feature_schema_sha256": "b" * 64,
        "issued_at_utc": "2026-01-15T00:00:00Z",
        "metrics": {
            "avg_uniqueness": 0.62,
            "bss": 0.08,
            "dsr": 0.96,
            "ece": 0.03,
            "holdout_auc": 0.61,
            "holdout_sharpe": 1.35,
            "pbo": 0.12,
            "purge_ratio": 0.04,
            "spiegelhalter_z": 0.45,
        },
        "model_id": "legacy-model-v0",
        "policy_sha256": "c" * 64,
        "reasons": [],
        "status": "APPROVED",
    }
    legacy_digest = hashlib.sha256(_canonical_json(legacy_unsigned).encode("utf-8")).hexdigest()
    legacy_payload = {**legacy_unsigned, "certificate_sha256": legacy_digest}

    legacy_cert = AuditCertificate.model_validate(legacy_payload)
    assert legacy_cert.metrics.n_effective_holdout is None
    assert legacy_cert.metrics.ece_ci_95 is None
    assert legacy_cert.metrics.sharpe_se is None
    assert verify_certificate_signature(legacy_cert) is True

    # New certificate produced by run_firewall_audit must include all 3 fields in JSON & SHA-256
    df = generate_planted_edge_dataset(
        n_bars_per_symbol=360,
        symbols=("BTC", "ETH"),
        seed=2026,
        freq="4h",
    )
    out_dir = tmp_path / "audit_out"
    res = run_firewall_audit(
        df,
        model_id="test-uncertainty-4h",
        output_dir=out_dir,
        n_splits=5,
        n_test_splits=2,
        num_boost_round=40,
        early_stopping_rounds=10,
    )

    cert = res.certificate
    assert cert.metrics.n_effective_holdout is not None
    assert cert.metrics.n_effective_holdout >= 1.0
    assert cert.metrics.ece_ci_95 is not None
    assert 0.0 <= cert.metrics.ece_ci_95[0] <= cert.metrics.ece_ci_95[1] <= 1.0
    assert cert.metrics.sharpe_se is not None
    assert cert.metrics.sharpe_se > 0.0
    assert verify_certificate_signature(cert) is True

    # Verify raw audit_certificate.json matches browser WebCrypto canonical SHA-256
    cert_path = out_dir / "audit_certificate.json"
    raw_json = json.loads(cert_path.read_text(encoding="utf-8"))
    for key in ("n_effective_holdout", "ece_ci_95", "sharpe_se"):
        assert key in raw_json["metrics"]
        assert raw_json["metrics"][key] is not None

    unsigned_from_disk = {k: v for k, v in raw_json.items() if k != "certificate_sha256"}
    disk_digest = hashlib.sha256(_canonical_json(unsigned_from_disk).encode("utf-8")).hexdigest()
    assert disk_digest == raw_json["certificate_sha256"]

    # Tampering with an uncertainty field must break signature verification
    tampered_metrics = cert.metrics.model_copy(
        update={"sharpe_se": round(cert.metrics.sharpe_se + 0.1234, 6)}
    )
    tampered_cert = cert.model_copy(update={"metrics": tampered_metrics})
    assert verify_certificate_signature(tampered_cert) is False

    # Direct sign_audit_certificate with unset uncertainty fields omits them cleanly
    minimal_metrics = FirewallMetrics(
        pbo=0.1,
        dsr=0.95,
        bss=0.05,
        ece=0.02,
        spiegelhalter_z=0.3,
        purge_ratio=0.02,
        avg_uniqueness=0.7,
        holdout_sharpe=1.2,
        holdout_auc=0.6,
    )
    minimal_cert = sign_audit_certificate(
        status="APPROVED",
        model_id="minimal-cert",
        feature_schema_sha256="b" * 64,
        policy_sha256="c" * 64,
        artifact_sha256="a" * 64,
        metrics=minimal_metrics,
        reasons=[],
    )
    assert verify_certificate_signature(minimal_cert) is True
