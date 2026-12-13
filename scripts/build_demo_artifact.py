"""Deterministic builder for a Firewall-APPROVED demo artifact bundle.

Generates the strictly causal `planted-edge` sandbox dataset, runs the full
Overfitting Firewall (`run_firewall_audit`), asserts `status == "APPROVED"`,
and writes `audit_certificate.json`, `model.txt`, and `bundle.json` to
`artifacts/demo_approved/` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.core.labeling import generate_planted_edge_dataset
from pitgate.firewall.gate import FirewallAuditResult, run_firewall_audit
from pitgate.funnel.predictor import FunnelPredictor

DEFAULT_OUTPUT_DIR: Path = _REPO_ROOT / "artifacts" / "demo_approved"


def build_demo_artifact(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    model_id: str = "pitgate-planted-edge-demo-v0.1",
    n_bars_per_symbol: int = 2400,
    seed: int = 2026,
    pit_data_path: Path | str | None = None,
) -> FirewallAuditResult:
    """Run the Overfitting Firewall on `planted-edge` and persist an APPROVED demo bundle."""
    out_path = Path(output_dir)
    raw_df = generate_planted_edge_dataset(
        n_bars_per_symbol=n_bars_per_symbol,
        symbols=("BTC", "ETH", "SOL"),
        seed=seed,
    )

    if pit_data_path is not None:
        pit_path = Path(pit_data_path)
        pit_path.parent.mkdir(parents=True, exist_ok=True)
        pit_df = raw_df.copy()
        if "source" not in pit_df.columns:
            pit_df["source"] = "planted_edge"
        pit_df.to_parquet(pit_path, index=False)

    result = run_firewall_audit(
        raw_df=raw_df,
        model_id=model_id,
        output_dir=out_path,
        n_splits=6,
        n_test_splits=2,
        max_holding_bars=2,
        pt_mult=2.5,
        sl_mult=2.5,
        calibrator_method="beta",
        run_causality_check=True,
    )

    if result.certificate.status != "APPROVED":
        raise RuntimeError(
            f"Expected APPROVED demo artifact, got {result.certificate.status} "
            f"(reasons={result.certificate.reasons})"
        )

    # Verify the generated bundle passes the fail-closed FunnelPredictor loader
    FunnelPredictor.from_artifact_dir(out_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic Firewall-APPROVED demo artifact bundle."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for audit_certificate.json, model.txt, and bundle.json.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="pitgate-planted-edge-demo-v0.1",
        help="Identifier recorded in the AuditCertificate.",
    )
    parser.add_argument(
        "--n-bars",
        type=int,
        default=2400,
        help="Number of hourly bars per symbol in the planted-edge sandbox.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Deterministic RNG seed for planted-edge generation.",
    )
    parser.add_argument(
        "--pit-data-path",
        type=Path,
        default=None,
        help="Optional Parquet output path for deterministic PIT demo bars.",
    )
    args = parser.parse_args()

    result = build_demo_artifact(
        output_dir=args.output_dir,
        model_id=args.model_id,
        n_bars_per_symbol=args.n_bars,
        seed=args.seed,
        pit_data_path=args.pit_data_path,
    )
    summary = {
        "status": result.certificate.status,
        "model_id": result.certificate.model_id,
        "output_dir": str(args.output_dir),
        "certificate_sha256": result.certificate.certificate_sha256,
        "artifact_sha256": result.certificate.artifact_sha256,
        "holdout_auc": result.certificate.metrics.holdout_auc,
        "holdout_sharpe": result.certificate.metrics.holdout_sharpe,
        "pbo": result.certificate.metrics.pbo,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
