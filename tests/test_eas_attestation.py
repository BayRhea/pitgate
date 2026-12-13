"""Unit tests for Base Sepolia EAS schema/ABI encoder, EIP-712 v2 draft builder,
cold-start offline verifier, and preparation script.
"""

from __future__ import annotations

import json
import re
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
    EAS_ATTEST_SELECTOR,
    EAS_ATTESTED_EVENT_TOPIC,
    EAS_GET_SCHEMA_SELECTOR,
    EAS_OFFCHAIN_DOMAIN_NAME,
    EAS_OFFCHAIN_DOMAIN_VERSION,
    EAS_OFFCHAIN_VERSION,
    EAS_REGISTER_SELECTOR,
    PITGATE_EAS_SCHEMA,
    PITGATE_EAS_SCHEMA_UID,
    ZERO_ADDRESS,
    ZERO_BYTES32,
    PitGateAttestationPayload,
    build_attest_calldata,
    build_easscan_form_fields,
    build_eip712_offchain_draft,
    build_get_schema_calldata,
    build_register_schema_calldata,
    compute_eas_schema_uid,
    decode_pitgate_attestation_data,
    encode_pitgate_attestation_data,
    event_topic,
    function_selector,
    keccak256_hex,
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


def test_pure_python_keccak256_standard_vectors_and_eas_selectors() -> None:
    # Standard Ethereum Keccak-256 vectors (0x01 padding, NOT SHA3-256 0x06)
    assert (
        keccak256_hex(b"")
        == "0xc5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    )
    assert function_selector("transfer(address,uint256)") == "0xa9059cbb"
    assert function_selector("balanceOf(address)") == "0x70a08231"

    # Official EAS function selectors & Attested event topic0
    assert EAS_REGISTER_SELECTOR == "0x60d7a278"
    assert EAS_ATTEST_SELECTOR == "0xf17325e7"
    assert EAS_GET_SCHEMA_SELECTOR == "0xa2ea7c6e"
    assert (
        EAS_ATTESTED_EVENT_TOPIC
        == event_topic("Attested(address,address,bytes32,bytes32)")
        == "0x8bf46bf4cfd674fa735a3d63ec1c9ad4153f033c290341f3a588b75685141b35"
    )


def test_compute_eas_schema_uid_abi_encode_packed() -> None:
    expected_packed = (
        PITGATE_EAS_SCHEMA.encode("utf-8")
        + bytes.fromhex(ZERO_ADDRESS[2:])
        + b"\x01"
    )
    expected_uid = keccak256_hex(expected_packed)
    computed = compute_eas_schema_uid(PITGATE_EAS_SCHEMA, ZERO_ADDRESS, True)
    assert computed == expected_uid == PITGATE_EAS_SCHEMA_UID
    assert computed != ZERO_BYTES32
    assert len(computed) == 66

    # Flipping revocable bit must change schemaUID
    non_revocable = compute_eas_schema_uid(PITGATE_EAS_SCHEMA, ZERO_ADDRESS, False)
    assert non_revocable != computed


def test_register_get_schema_and_attest_calldata_word_alignment() -> None:
    # 1. register(string,address,bool) -> 0x60d7a278
    reg = build_register_schema_calldata(PITGATE_EAS_SCHEMA, ZERO_ADDRESS, True)
    assert reg.startswith("0x60d7a278")
    reg_body = bytes.fromhex(reg[10:])
    assert len(reg_body) % 32 == 0
    # Word 0: dynamic string offset = 0x60 (96)
    assert int.from_bytes(reg_body[0:32], "big") == 0x60
    # Word 1: resolver = ZERO_ADDRESS
    assert reg_body[32:64] == b"\x00" * 32
    # Word 2: revocable = true (1)
    assert int.from_bytes(reg_body[64:96], "big") == 1
    # Tail: length + UTF-8 schema bytes
    schema_bytes = PITGATE_EAS_SCHEMA.encode("utf-8")
    assert int.from_bytes(reg_body[96:128], "big") == len(schema_bytes)
    assert reg_body[128 : 128 + len(schema_bytes)] == schema_bytes

    # 2. getSchema(bytes32) -> 0xa2ea7c6e
    get_sc = build_get_schema_calldata(PITGATE_EAS_SCHEMA_UID)
    assert get_sc == "0xa2ea7c6e" + PITGATE_EAS_SCHEMA_UID[2:]

    # 3. attest((bytes32,(address,uint64,bool,bytes32,bytes,uint256))) -> 0xf17325e7
    payload = _sample_payload()
    encoded_data = encode_pitgate_attestation_data(payload)
    encoded_bytes = bytes.fromhex(encoded_data[2:])
    att = build_attest_calldata(payload, schema_uid=PITGATE_EAS_SCHEMA_UID)
    assert att.startswith("0xf17325e7")
    att_body = bytes.fromhex(att[10:])
    assert len(att_body) % 32 == 0

    # Word 0: outer dynamic tuple offset = 0x20
    assert int.from_bytes(att_body[0:32], "big") == 0x20
    # Word 1: schemaUid
    assert "0x" + att_body[32:64].hex() == PITGATE_EAS_SCHEMA_UID
    # Word 2: inner request.data offset = 0x40
    assert int.from_bytes(att_body[64:96], "big") == 0x40
    # Word 3: recipient = ZERO_ADDRESS
    assert att_body[96:128] == b"\x00" * 32
    # Word 4: expirationTime = 0
    assert int.from_bytes(att_body[128:160], "big") == 0
    # Word 5: revocable = true
    assert int.from_bytes(att_body[160:192], "big") == 1
    # Word 6: refUID = ZERO_BYTES32
    assert att_body[192:224] == b"\x00" * 32
    # Word 7: bytes data offset = 0xc0
    assert int.from_bytes(att_body[224:256], "big") == 0xC0
    # Word 8: value = 0
    assert int.from_bytes(att_body[256:288], "big") == 0
    # Word 9: len(data)
    assert int.from_bytes(att_body[288:320], "big") == len(encoded_bytes)
    assert att_body[320 : 320 + len(encoded_bytes)] == encoded_bytes

    # Fail-closed on zero schemaUid
    with pytest.raises(ValueError, match="zero placeholder"):
        build_attest_calldata(payload, schema_uid=ZERO_BYTES32)


def test_prepare_script_emits_deterministic_calldata_and_frontend_parity(
    tmp_path: Path,
) -> None:
    script_path = _REPO_ROOT / "scripts" / "prepare_eas_attestation.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--json"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    bundle = json.loads(proc.stdout)
    assert bundle["schemaUid"] == PITGATE_EAS_SCHEMA_UID
    assert "attestationUid" not in bundle
    assert bundle["registerCalldata"] == build_register_schema_calldata()
    assert bundle["getSchemaCalldata"] == build_get_schema_calldata(
        PITGATE_EAS_SCHEMA_UID
    )
    ref = load_real_market_audit_reference(_REPO_ROOT / "REAL_MARKET_AUDIT.md")
    assert bundle["attestCalldata"] == build_attest_calldata(
        ref, schema_uid=PITGATE_EAS_SCHEMA_UID
    )

    # Cross-check frontend TypeScript constants in frontend/src/utils/easCalldata.ts
    ts_path = _REPO_ROOT / "frontend" / "src" / "utils" / "easCalldata.ts"
    ts_src = ts_path.read_text(encoding="utf-8")

    def _extract_ts_const(name: str) -> str:
        m = re.search(rf"export const {name}\s*=\s*\"([^\"]+)\";", ts_src)
        assert m is not None, f"Missing TS constant {name}"
        return m.group(1)

    assert _extract_ts_const("EAS_REGISTER_SELECTOR") == EAS_REGISTER_SELECTOR
    assert _extract_ts_const("EAS_ATTEST_SELECTOR") == EAS_ATTEST_SELECTOR
    assert _extract_ts_const("EAS_GET_SCHEMA_SELECTOR") == EAS_GET_SCHEMA_SELECTOR
    assert _extract_ts_const("EAS_ATTESTED_EVENT_TOPIC") == EAS_ATTESTED_EVENT_TOPIC
    assert _extract_ts_const("PITGATE_EAS_SCHEMA") == PITGATE_EAS_SCHEMA
    assert _extract_ts_const("PITGATE_EAS_SCHEMA_UID") == PITGATE_EAS_SCHEMA_UID

    # Cross-check embedded real-market exp4_honest_causal payload fields
    assert ref.certificate_sha256 in ts_src
    assert ref.model_id in ts_src
    assert ref.dataset_sha256 in ts_src
    assert str(ref.audited_at_unix) in ts_src
    assert ref.policy_version in ts_src
    assert encode_pitgate_attestation_data(ref) == bundle["easscanForm"]["encodedData"]
