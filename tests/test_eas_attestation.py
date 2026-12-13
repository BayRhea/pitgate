"""Unit tests for Base Sepolia EAS schema/ABI encoder, EIP-712 v2 draft builder,
cold-start offline verifier, and preparation script.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from pitgate.attestation.eas import (
    BASE_SEPOLIA_CHAIN_ID,
    BASE_SEPOLIA_EAS_CONTRACT,
    BASE_SEPOLIA_EASSCAN_BASE_URL,
    BASE_SEPOLIA_SCHEMA_REGISTRY,
    EAS_OFFCHAIN_DOMAIN_NAME,
    EAS_OFFCHAIN_DOMAIN_VERSION,
    EAS_OFFCHAIN_VERSION,
    PITGATE_EAS_SCHEMA,
    ZERO_ADDRESS,
    ZERO_BYTES32,
    PitGateAttestationPayload,
    build_easscan_form_fields,
    build_eip712_offchain_draft,
    decode_pitgate_attestation_data,
    encode_pitgate_attestation_data,
    load_real_market_audit_reference,
    payload_from_certificate,
    verify_eas_record,
)
from pitgate.firewall.gate import sign_audit_certificate
from specs.contracts import AuditCertificate, FirewallMetrics

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_payload(*, status: str = "REJECTED") -> PitGateAttestationPayload:
    return PitGateAttestationPayload(
        certificate_sha256="0x0b5b8ed7ad6eb064e7c448055397a7d5bb93610edecc80df5eaa96a48c3f2600",
        model_id="hyperliquid-4h-exp4_honest_causal",
        audit_status=status,
        dataset_sha256="6ec88d1a4dc46183e467e0859729a54981af9468f8e021cbd6ac2d51babce3da",
        audited_at_unix=1797150091,
        policy_version="v0.1:d30145eff8240bff",
    )


def _signed_certificate(*, status: str = "APPROVED") -> AuditCertificate:
    metrics = FirewallMetrics(
        pbo=0.10,
        dsr=0.98,
        bss=0.05,
        ece=0.015,
        spiegelhalter_z=0.5,
        purge_ratio=0.05,
        avg_uniqueness=0.60,
        holdout_sharpe=1.20,
        holdout_auc=0.62,
    )
    return sign_audit_certificate(
        status=status,
        model_id="pitgate-demo-v02",
        feature_schema_sha256="a" * 64,
        policy_sha256="b" * 64,
        artifact_sha256="c" * 64,
        metrics=metrics,
        reasons=[] if status == "APPROVED" else ["holdout_auc_below_min:0.5172<0.5400"],
        issued_at_utc=datetime(2026, 12, 13, 8, 21, 31, tzinfo=timezone.utc),
    )


def test_abi_encode_decode_deterministic_solidity_layout() -> None:
    payload = _sample_payload()
    encoded_1 = encode_pitgate_attestation_data(payload)
    encoded_2 = encode_pitgate_attestation_data(payload)
    assert encoded_1 == encoded_2
    assert encoded_1.startswith("0x")

    raw = bytes.fromhex(encoded_1[2:])
    assert len(raw) >= 192
    assert len(raw) % 32 == 0

    # Slot 0: bytes32 certificateSha256
    assert "0x" + raw[0:32].hex() == payload.certificate_sha256
    # Slot 1: first dynamic string starts immediately after 192-byte head
    assert int.from_bytes(raw[32:64], "big") == 192
    # Slot 4: uint64 auditedAtUnix (upper 24 bytes zero, lower 8 bytes big-endian)
    assert raw[128:152] == b"\x00" * 24
    assert int.from_bytes(raw[152:160], "big") == payload.audited_at_unix

    decoded = decode_pitgate_attestation_data(encoded_1)
    assert decoded == payload
    assert decode_pitgate_attestation_data(raw) == payload


def test_abi_decoder_fail_closed_on_corruptions() -> None:
    payload = _sample_payload()
    raw = bytearray(bytes.fromhex(encode_pitgate_attestation_data(payload)[2:]))

    # 1. Non-zero byte in upper 24 bytes of uint64 slot (bytes 128..152)
    bad_uint64 = bytearray(raw)
    bad_uint64[128] = 0x01
    with pytest.raises(ValueError, match="upper 24 zero-byte"):
        decode_pitgate_attestation_data(bytes(bad_uint64))

    # 2. Non-zero padding byte in dynamic string (`auditStatus` = "REJECTED", 8 bytes -> 24 zero pad bytes)
    off_status = int.from_bytes(raw[64:96], "big")
    bad_padding = bytearray(raw)
    bad_padding[off_status + 32 + len("REJECTED")] = 0xFF
    with pytest.raises(ValueError, match="Non-zero ABI padding"):
        decode_pitgate_attestation_data(bytes(bad_padding))

    # 3. Corrupted / out-of-bounds offset in head
    bad_offset = bytearray(raw)
    bad_offset[32:64] = (len(raw) + 64).to_bytes(32, "big")
    with pytest.raises(ValueError, match="Non-canonical offset"):
        decode_pitgate_attestation_data(bytes(bad_offset))

    # 4. Trailing garbage bytes after canonical tail
    with pytest.raises(ValueError, match="Trailing garbage"):
        decode_pitgate_attestation_data(bytes(raw) + (b"\x00" * 32))

    # 5. Truncated buffer (< 192 bytes)
    with pytest.raises(ValueError, match=">= 192"):
        decode_pitgate_attestation_data(bytes(raw[:160]))


def test_payload_from_certificate_verifies_canonical_signature() -> None:
    cert = _signed_certificate(status="APPROVED")
    payload = payload_from_certificate(cert)
    assert payload.certificate_sha256 == "0x" + cert.certificate_sha256
    assert payload.model_id == cert.model_id
    assert payload.audit_status == "APPROVED"
    assert payload.dataset_sha256 == cert.artifact_sha256
    assert payload.audited_at_unix == int(cert.issued_at_utc.timestamp())

    # Tampering status invalidates canonical SHA-256 -> fail-closed
    tampered = cert.model_copy(update={"status": "REJECTED"})
    with pytest.raises(ValueError, match="verification failed"):
        payload_from_certificate(tampered)


def test_eip712_offchain_v2_draft_matches_base_sepolia_eas() -> None:
    payload = _sample_payload()
    draft = build_eip712_offchain_draft(payload)

    assert draft["status"] == "UNSIGNED_DRAFT"
    assert draft["signingMode"] == "BROWSER_METAMASK_ONLY"
    assert draft["primaryType"] == "Attest"

    domain = draft["domain"]
    assert domain == {
        "name": EAS_OFFCHAIN_DOMAIN_NAME,
        "version": EAS_OFFCHAIN_DOMAIN_VERSION,
        "chainId": BASE_SEPOLIA_CHAIN_ID,
        "verifyingContract": BASE_SEPOLIA_EAS_CONTRACT,
    }
    assert domain["chainId"] == 84532
    assert domain["verifyingContract"] == "0x4200000000000000000000000000000000000021"

    attest_fields = [(f["name"], f["type"]) for f in draft["types"]["Attest"]]
    assert attest_fields == [
        ("version", "uint16"),
        ("schema", "bytes32"),
        ("recipient", "address"),
        ("time", "uint64"),
        ("expirationTime", "uint64"),
        ("revocable", "bool"),
        ("refUID", "bytes32"),
        ("data", "bytes"),
        ("salt", "bytes32"),
    ]

    msg = draft["message"]
    assert msg["version"] == EAS_OFFCHAIN_VERSION == 2
    assert msg["schema"] == ZERO_BYTES32
    assert msg["recipient"] == ZERO_ADDRESS
    assert msg["time"] == payload.audited_at_unix
    assert msg["expirationTime"] == 0
    assert msg["revocable"] is True
    assert msg["refUID"] == ZERO_BYTES32
    assert msg["data"] == encode_pitgate_attestation_data(payload)
    assert msg["salt"].startswith("0x") and len(msg["salt"]) == 66

    # Browser form fields match schema and Base Sepolia contracts
    form = build_easscan_form_fields(payload)
    assert form["schema"] == PITGATE_EAS_SCHEMA
    assert form["chainId"] == 84532
    assert form["easContract"] == BASE_SEPOLIA_EAS_CONTRACT
    assert form["schemaRegistryContract"] == BASE_SEPOLIA_SCHEMA_REGISTRY
    assert form["easscanBaseUrl"] == BASE_SEPOLIA_EASSCAN_BASE_URL
    assert len(form["fields"]) == 6


def test_verify_eas_record_valid_and_fail_closed_cases() -> None:
    cert = _signed_certificate(status="APPROVED")
    payload = payload_from_certificate(cert)
    encoded = encode_pitgate_attestation_data(payload)

    schema_uid = "0x" + ("11" * 32)
    attestation_uid = "0x" + ("22" * 32)
    valid_record = {
        "chainId": BASE_SEPOLIA_CHAIN_ID,
        "easContract": BASE_SEPOLIA_EAS_CONTRACT,
        "schemaUid": schema_uid,
        "attestationUid": attestation_uid,
        "certificateSha256": payload.certificate_sha256,
        "easscanUrl": f"{BASE_SEPOLIA_EASSCAN_BASE_URL}/attestation/view/{attestation_uid}",
        "encodedData": encoded,
    }

    ok = verify_eas_record(
        valid_record,
        expected_certificate_sha256=cert.certificate_sha256,
        certificate=cert,
    )
    assert ok.valid is True
    assert ok.errors == ()
    assert ok.decoded_payload == payload

    # Zero placeholder UIDs must be rejected for recorded attestations
    zero_uid_rec = dict(valid_record, schemaUid=ZERO_BYTES32)
    assert verify_eas_record(zero_uid_rec).valid is False

    # Invalid hex UID
    bad_uid_rec = dict(valid_record, attestationUid="0x1234")
    assert verify_eas_record(bad_uid_rec).valid is False

    # Wrong network / non-Base-Sepolia EASScan URL
    wrong_url_rec = dict(
        valid_record,
        easscanUrl=f"https://easscan.org/attestation/view/{attestation_uid}",
    )
    assert verify_eas_record(wrong_url_rec).valid is False

    # Query-string spoofing on URL
    query_url_rec = dict(
        valid_record,
        easscanUrl=f"{BASE_SEPOLIA_EASSCAN_BASE_URL}/attestation/view/{attestation_uid}?x=1",
    )
    assert verify_eas_record(query_url_rec).valid is False

    # Tampered certificateSha256 mismatch
    tampered_sha_rec = dict(valid_record, certificateSha256="0x" + ("ff" * 32))
    res_tampered = verify_eas_record(tampered_sha_rec)
    assert res_tampered.valid is False
    assert any("mismatch" in err for err in res_tampered.errors)

    # Wrong expected_certificate_sha256
    assert (
        verify_eas_record(
            valid_record, expected_certificate_sha256="0x" + ("ee" * 32)
        ).valid
        is False
    )

    # Wrong chainId
    assert verify_eas_record(dict(valid_record, chainId=1)).valid is False


def test_load_real_market_audit_reference_and_fail_closed(tmp_path: Path) -> None:
    ref = load_real_market_audit_reference(_REPO_ROOT / "REAL_MARKET_AUDIT.md")
    assert ref.model_id == "hyperliquid-4h-exp4_honest_causal"
    assert ref.audit_status == "REJECTED"
    assert (
        ref.certificate_sha256
        == "0x0b5b8ed7ad6eb064e7c448055397a7d5bb93610edecc80df5eaa96a48c3f2600"
    )
    assert (
        ref.dataset_sha256
        == "6ec88d1a4dc46183e467e0859729a54981af9468f8e021cbd6ac2d51babce3da"
    )
    assert ref.policy_version == "v0.1:d30145eff8240bff"

    # Missing file -> fail-closed
    with pytest.raises(ValueError, match="not found"):
        load_real_market_audit_reference(tmp_path / "missing.md")

    # Incomplete markdown without hashes -> fail-closed
    incomplete_md = tmp_path / "incomplete.md"
    incomplete_md.write_text("# Incomplete Report\nNo hashes here.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing"):
        load_real_market_audit_reference(incomplete_md)


def test_prepare_script_cold_start_deterministic_without_artifacts(tmp_path: Path) -> None:
    script_path = _REPO_ROOT / "scripts" / "prepare_eas_attestation.py"
    cmd = [sys.executable, str(script_path), "--json"]

    # Run from an isolated empty working directory (no artifacts/ directory)
    proc_1 = subprocess.run(
        cmd,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    proc_2 = subprocess.run(
        cmd,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc_1.stdout == proc_2.stdout

    bundle = json.loads(proc_1.stdout)
    assert bundle["status"] == "UNSIGNED_DRAFT"
    assert bundle["easscanForm"]["schema"] == PITGATE_EAS_SCHEMA
    assert bundle["eip712OffchainDraft"]["status"] == "UNSIGNED_DRAFT"
    assert bundle["eip712OffchainDraft"]["domain"]["chainId"] == 84532
    assert bundle["eip712OffchainDraft"]["message"]["schema"] == ZERO_BYTES32

    # Also test --certificate mode with a valid signed certificate JSON
    cert = _signed_certificate(status="APPROVED")
    cert_file = tmp_path / "cert.json"
    cert_file.write_text(cert.model_dump_json(), encoding="utf-8")
    proc_cert = subprocess.run(
        [sys.executable, str(script_path), "--certificate", str(cert_file), "--json"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    cert_bundle = json.loads(proc_cert.stdout)
    assert cert_bundle["source"]["signatureVerified"] is True
    assert (
        cert_bundle["easscanForm"]["fields"][0]["value"]
        == "0x" + cert.certificate_sha256
    )

    # Tampered certificate JSON must fail closed with non-zero exit code
    tampered_cert = cert.model_copy(update={"status": "REJECTED"})
    tampered_file = tmp_path / "tampered.json"
    tampered_file.write_text(tampered_cert.model_dump_json(), encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(script_path), "--certificate", str(tampered_file), "--json"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode != 0
