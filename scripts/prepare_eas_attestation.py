#!/usr/bin/env python3
"""Prepare deterministic Base Sepolia EAS schema, form values, ABI payload,
and unsigned EIP-712 Off-Chain v2 draft for browser MetaMask signing.

Cold-start safe (requires zero `artifacts/` files, zero network calls, and zero
private keys). Never fabricates `schemaUid` or `attestationUid`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from pitgate.attestation.eas import (
    PITGATE_EAS_SCHEMA,
    ZERO_ADDRESS,
    ZERO_BYTES32,
    build_attest_calldata,
    build_easscan_form_fields,
    build_eip712_offchain_draft,
    build_get_schema_calldata,
    build_register_schema_calldata,
    compute_eas_schema_uid,
    decode_pitgate_attestation_data,
    load_real_market_audit_reference,
    payload_from_certificate,
)


def prepare_eas_bundle(
    *,
    certificate_path: Path | None = None,
    audit_md_path: Path | None = None,
    experiment_id: str = "exp4_honest_causal",
    dataset_sha256: str | None = None,
    policy_version: str | None = None,
    schema_uid: str = ZERO_BYTES32,
) -> dict[str, Any]:
    """Build and self-verify a deterministic unsigned EAS attestation bundle."""
    if certificate_path is not None:
        raw_cert = json.loads(certificate_path.read_text(encoding="utf-8"))
        payload = payload_from_certificate(
            raw_cert,
            dataset_sha256=dataset_sha256,
            policy_version=policy_version,
        )
        source_meta = {
            "mode": "audit_certificate_json",
            "path": str(certificate_path),
            "signatureVerified": True,
        }
    else:
        resolved_md = audit_md_path if audit_md_path is not None else (_REPO_ROOT / "REAL_MARKET_AUDIT.md")
        payload = load_real_market_audit_reference(
            resolved_md,
            experiment_id=experiment_id,
        )
        source_meta = {
            "mode": "real_market_audit_markdown",
            "path": str(resolved_md),
            "experimentId": experiment_id,
        }

    form = build_easscan_form_fields(payload)
    # Round-trip self-check (fail-closed)
    decoded = decode_pitgate_attestation_data(form["encodedData"])
    if decoded != payload:
        raise RuntimeError("ABI encode/decode round-trip verification failed")

    deterministic_schema_uid = compute_eas_schema_uid(
        PITGATE_EAS_SCHEMA,
        ZERO_ADDRESS,
        True,
    )
    resolved_schema_uid = (
        deterministic_schema_uid if schema_uid == ZERO_BYTES32 else schema_uid
    )
    register_calldata = build_register_schema_calldata(
        PITGATE_EAS_SCHEMA,
        ZERO_ADDRESS,
        True,
    )
    get_schema_calldata = build_get_schema_calldata(resolved_schema_uid)
    attest_calldata = build_attest_calldata(
        payload,
        schema_uid=resolved_schema_uid,
    )

    eip712_draft = build_eip712_offchain_draft(
        payload,
        schema_uid=schema_uid,
    )

    return {
        "status": "UNSIGNED_DRAFT",
        "source": source_meta,
        "schemaUid": resolved_schema_uid,
        "registerCalldata": register_calldata,
        "getSchemaCalldata": get_schema_calldata,
        "attestCalldata": attest_calldata,
        "easscanForm": form,
        "eip712OffchainDraft": eip712_draft,
    }


def _format_human_summary(bundle: dict[str, Any]) -> str:
    form = bundle["easscanForm"]
    draft = bundle["eip712OffchainDraft"]
    lines = [
        "=== PitGate Base Sepolia EAS Attestation Draft (UNSIGNED_DRAFT) ===",
        f"Network          : {form['network']} (chainId={form['chainId']})",
        f"EAS Contract     : {form['easContract']}",
        f"SchemaRegistry   : {form['schemaRegistryContract']}",
        f"Create Schema URL: {form['easscanCreateSchemaUrl']}",
        f"Schema UID       : {bundle['schemaUid']}",
        f"Revocable        : {form['revocable']}",
        "",
        "--- Exact EAS Schema String (copy-paste into SchemaRegistry) ---",
        form["schema"],
        "",
        "--- Deterministic Calldata (Base Sepolia SchemaRegistry & EAS) ---",
        f"  registerCalldata : {bundle['registerCalldata']}",
        f"  attestCalldata   : {bundle['attestCalldata']}",
        "",
        "--- Exact 6 Schema Field Values (copy-paste into EASScan Attest) ---",
    ]
    for field in form["fields"]:
        lines.append(f"  {field['type']:<7} {field['name']:<20} = {field['value']}")
    lines.extend(
        [
            "",
            "--- Deterministic Solidity ABI Encoded Data ---",
            form["encodedData"],
            "",
            "--- EIP-712 Off-Chain v2 Draft Summary ---",
            f"  status            : {draft['status']}",
            f"  signingMode       : {draft['signingMode']}",
            f"  domain            : {draft['domain']['name']} v{draft['domain']['version']} "
            f"(chainId={draft['domain']['chainId']}, contract={draft['domain']['verifyingContract']})",
            f"  schema (placeholder): {draft['message']['schema']}",
            f"  salt (deterministic): {draft['message']['salt']}",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Base Sepolia EAS schema, field values, and EIP-712 v2 draft (zero private keys)."
    )
    parser.add_argument(
        "--certificate",
        type=Path,
        default=None,
        help="Optional path to a signed PitGate AuditCertificate JSON file.",
    )
    parser.add_argument(
        "--audit-md",
        type=Path,
        default=None,
        help="Optional path to REAL_MARKET_AUDIT.md (default: repo root).",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="exp4_honest_causal",
        help="Experiment ID to extract from REAL_MARKET_AUDIT.md (default: exp4_honest_causal).",
    )
    parser.add_argument(
        "--dataset-sha256",
        type=str,
        default=None,
        help="Optional 64-hex dataset SHA-256 override when using --certificate.",
    )
    parser.add_argument(
        "--policy-version",
        type=str,
        default=None,
        help="Optional policyVersion override when using --certificate.",
    )
    parser.add_argument(
        "--schema-uid",
        type=str,
        default=ZERO_BYTES32,
        help="Optional registered Base Sepolia schemaUid (default: 0x00...00 placeholder).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure deterministic JSON to stdout.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the deterministic JSON bundle.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bundle = prepare_eas_bundle(
        certificate_path=args.certificate,
        audit_md_path=args.audit_md,
        experiment_id=args.experiment,
        dataset_sha256=args.dataset_sha256,
        policy_version=args.policy_version,
        schema_uid=args.schema_uid,
    )
    serialized = json.dumps(bundle, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")

    if args.json:
        sys.stdout.write(serialized)
    else:
        print(_format_human_summary(bundle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
