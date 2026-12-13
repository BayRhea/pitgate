"""PitGate command-line interface (CI/CD-friendly exit codes, zero LLM, zero pickle)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pitgate.firewall.predictions_audit import (
    PredictionSchemaError,
    audit_predictions_file,
    serialize_certificate_json,
)

EXIT_APPROVED: int = 0
EXIT_ERROR: int = 1
EXIT_REJECTED: int = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pitgate",
        description="PitGate deterministic overfitting firewall & predictions auditor.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_p = subparsers.add_parser(
        "audit-predictions",
        help="Audit an external CSV/Parquet prediction file and emit a SHA-256 certificate.",
    )
    audit_p.add_argument(
        "--input",
        required=True,
        help="Path to input CSV or Parquet file containing timestamped predictions.",
    )
    audit_p.add_argument(
        "--output",
        default=None,
        help="Optional path to write the signed canonical JSON AuditCertificate.",
    )
    audit_p.add_argument(
        "--model-id",
        default=None,
        help="Optional model identifier (defaults to input filename stem).",
    )
    audit_p.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="Number of strategy/hyperparameter trials tested (DSR penalty, >= 1).",
    )
    audit_p.add_argument(
        "--cost-bps",
        type=float,
        default=15.0,
        help="Round-trip trading cost in bps applied when net_return is absent (default: 15.0).",
    )
    audit_p.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Decision probability threshold in [0.0, 1.0] (default: 0.50).",
    )
    audit_p.add_argument(
        "--policy",
        default=None,
        help="Optional path to custom audit_policy.yaml.",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute PitGate CLI and return CI/CD exit code (0=APPROVED, 2=REJECTED, 1=ERROR)."""
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_ERROR
        return EXIT_APPROVED if code == 0 else EXIT_ERROR

    if args.command == "audit-predictions":
        try:
            cert = audit_predictions_file(
                input_path=args.input,
                output_path=args.output,
                model_id=args.model_id,
                n_trials=args.n_trials,
                cost_bps=args.cost_bps,
                decision_threshold=args.threshold,
                policy_path=args.policy,
            )
        except (PredictionSchemaError, ValueError, OSError) as exc:
            print(f"pitgate error: {exc}", file=sys.stderr)
            return EXIT_ERROR

        print(serialize_certificate_json(cert))
        return EXIT_APPROVED if cert.status == "APPROVED" else EXIT_REJECTED

    print(f"pitgate error: unknown command '{args.command}'", file=sys.stderr)
    return EXIT_ERROR


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":  # pragma: no cover
    main()
