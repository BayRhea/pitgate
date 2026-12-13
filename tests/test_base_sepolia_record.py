"""Offline verification tests for the confirmed Base Sepolia EAS on-chain record."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pitgate.attestation.eas import (
    BASE_SEPOLIA_CHAIN_ID,
    BASE_SEPOLIA_EAS_CONTRACT,
    BASE_SEPOLIA_EASSCAN_BASE_URL,
    BASE_SEPOLIA_NETWORK_NAME,
    BASE_SEPOLIA_SCHEMA_REGISTRY,
    PITGATE_EAS_SCHEMA,
    ZERO_ADDRESS,
    ZERO_BYTES32,
    PitGateAttestationPayload,
    compute_eas_schema_uid,
    decode_pitgate_attestation_data,
    encode_pitgate_attestation_data,
    load_real_market_audit_reference,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORD_PATH = REPO_ROOT / "attestations" / "base_sepolia_real_market_4h.json"
FRONTEND_EAS_TS = REPO_ROOT / "frontend" / "src" / "utils" / "easCalldata.ts"

BYTES32_LOWER_RE = re.compile(r"^0x[0-9a-f]{64}$")

CONFIRMED_ONCHAIN_ENCODED_DATA = (
    "0x0b5b8ed7ad6eb064e7c448055397a7d5bb93610edecc80df5eaa96a48c3f2600"
    "00000000000000000000000000000000000000000000000000000000000000c0"
    "0000000000000000000000000000000000000000000000000000000000000120"
    "0000000000000000000000000000000000000000000000000000000000000160"
    "000000000000000000000000000000000000000000000000000000006b1e558b"
    "00000000000000000000000000000000000000000000000000000000000001c0"
    "0000000000000000000000000000000000000000000000000000000000000021"
    "68797065726c69717569642d34682d657870345f686f6e6573745f6361757361"
    "6c00000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000008"
    "52454a4543544544000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000040"
    "3665633838643161346463343631383365343637653038353937323961353439"
    "3831616639343638663865303231636264366163326435316261626365336461"
    "0000000000000000000000000000000000000000000000000000000000000015"
    "76302e313a643330313435656666383234306266660000000000000000000000"
)


def _load_record() -> dict[str, object]:
    assert RECORD_PATH.is_file(), f"Missing on-chain record: {RECORD_PATH}"
    return json.loads(RECORD_PATH.read_text(encoding="utf-8"))


def test_base_sepolia_record_status_schema_and_hashes() -> None:
    record = _load_record()

    assert record["status"] == "CONFIRMED_ONCHAIN"
    assert record["network"] == BASE_SEPOLIA_NETWORK_NAME
    assert record["chainId"] == BASE_SEPOLIA_CHAIN_ID
    assert record["easContract"] == BASE_SEPOLIA_EAS_CONTRACT
    assert record["schemaRegistryContract"] == BASE_SEPOLIA_SCHEMA_REGISTRY

    expected_schema_uid = compute_eas_schema_uid(
        PITGATE_EAS_SCHEMA, ZERO_ADDRESS, True
    )
    assert record["schemaUid"] == expected_schema_uid

    attestation_uid = record["attestationUid"]
    tx_hash = record["txHash"]
    assert isinstance(attestation_uid, str)
    assert isinstance(tx_hash, str)
    assert BYTES32_LOWER_RE.match(attestation_uid)
    assert BYTES32_LOWER_RE.match(tx_hash)
    assert attestation_uid != ZERO_BYTES32
    assert tx_hash != ZERO_BYTES32

    assert (
        record["easscanUrl"]
        == f"{BASE_SEPOLIA_EASSCAN_BASE_URL}/attestation/view/{attestation_uid}"
    )
    assert (
        record["easscanSchemaUrl"]
        == f"{BASE_SEPOLIA_EASSCAN_BASE_URL}/schema/view/{expected_schema_uid}"
    )
    assert record["basescanTxUrl"] == f"https://sepolia.basescan.org/tx/{tx_hash}"


def test_base_sepolia_record_abi_encoded_data_byte_exact() -> None:
    record = _load_record()
    payload = PitGateAttestationPayload(
        certificate_sha256=str(record["certificateSha256"]),
        model_id=str(record["modelId"]),
        audit_status=str(record["auditStatus"]),
        dataset_sha256=str(record["datasetSha256"]),
        audited_at_unix=int(record["auditedAtUnix"]),  # type: ignore[arg-type]
        policy_version=str(record["policyVersion"]),
    )

    backend_encoded = encode_pitgate_attestation_data(payload)
    assert record["encodedData"] == backend_encoded
    assert record["encodedData"] == CONFIRMED_ONCHAIN_ENCODED_DATA

    decoded = decode_pitgate_attestation_data(str(record["encodedData"]))
    assert decoded == payload

    reference = load_real_market_audit_reference()
    assert decoded == reference


def test_frontend_eas_calldata_matches_confirmed_record() -> None:
    record = _load_record()
    ts_source = FRONTEND_EAS_TS.read_text(encoding="utf-8")

    assert "CONFIRMED_REAL_MARKET_4H_ATTESTATION" in ts_source
    assert str(record["attestationUid"]) in ts_source
    assert str(record["txHash"]) in ts_source
    assert str(record["schemaUid"]) in ts_source
