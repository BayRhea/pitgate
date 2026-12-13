"""Deterministic Base Sepolia EAS schema/ABI encoder, EIP-712 v2 draft builder,
and cold-start offline attestation verifier.

Design guarantees:
- Pure Python standard library for ABI encoding/decoding (zero web3/eth_abi bloat).
- Zero private keys: never generates, stores, or requests any wallet private key.
- Zero LLM SDKs and zero pickle/joblib usage.
- Strict fail-closed Solidity ABI decoding for
  `(bytes32, string, string, string, uint64, string)` with head = 192 bytes.
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pitgate.firewall.gate import verify_certificate_signature
from specs.contracts import AuditCertificate

# Official Base Sepolia EAS deployment constants
BASE_SEPOLIA_CHAIN_ID: int = 84532
BASE_SEPOLIA_NETWORK_NAME: str = "Base Sepolia"
BASE_SEPOLIA_EAS_CONTRACT: str = "0x4200000000000000000000000000000000000021"
BASE_SEPOLIA_SCHEMA_REGISTRY: str = "0x4200000000000000000000000000000000000020"
BASE_SEPOLIA_EASSCAN_BASE_URL: str = "https://base-sepolia.easscan.org"
BASE_SEPOLIA_EASSCAN_HOST: str = "base-sepolia.easscan.org"

ZERO_BYTES32: str = "0x" + ("00" * 32)
ZERO_ADDRESS: str = "0x" + ("00" * 20)

# Canonical PitGate EAS Schema (6 fields, ABI head = 6 * 32 = 192 bytes)
PITGATE_EAS_SCHEMA: str = (
    "bytes32 certificateSha256, "
    "string modelId, "
    "string auditStatus, "
    "string datasetSha256, "
    "uint64 auditedAtUnix, "
    "string policyVersion"
)

PITGATE_EAS_SCHEMA_FIELDS: tuple[tuple[str, str], ...] = (
    ("bytes32", "certificateSha256"),
    ("string", "modelId"),
    ("string", "auditStatus"),
    ("string", "datasetSha256"),
    ("uint64", "auditedAtUnix"),
    ("string", "policyVersion"),
)

# Standard EAS Off-Chain v2 EIP-712 Domain & Primary Types
EAS_OFFCHAIN_DOMAIN_NAME: str = "EAS Attestation"
EAS_OFFCHAIN_DOMAIN_VERSION: str = "1.0.0"
EAS_OFFCHAIN_VERSION: int = 2

EAS_OFFCHAIN_ATTEST_TYPES: dict[str, list[dict[str, str]]] = {
    "EIP712Domain": [
        {"name": "name", "type": "string"},
        {"name": "version", "type": "string"},
        {"name": "chainId", "type": "uint256"},
        {"name": "verifyingContract", "type": "address"},
    ],
    "Attest": [
        {"name": "version", "type": "uint16"},
        {"name": "schema", "type": "bytes32"},
        {"name": "recipient", "type": "address"},
        {"name": "time", "type": "uint64"},
        {"name": "expirationTime", "type": "uint64"},
        {"name": "revocable", "type": "bool"},
        {"name": "refUID", "type": "bytes32"},
        {"name": "data", "type": "bytes"},
        {"name": "salt", "type": "bytes32"},
    ],
}

_ABI_HEAD_BYTES: int = 192  # 6 slots * 32 bytes
_UINT64_MAX: int = (1 << 64) - 1
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BYTES32_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
_ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_VALID_AUDIT_STATUSES = frozenset({"APPROVED", "REJECTED"})


def _normalize_bytes32(value: str, field_name: str) -> str:
    """Validate and normalize a 32-byte hex value to lowercase `0x...`."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a hex string")
    if _BYTES32_RE.match(value):
        return "0x" + value[2:].lower()
    if _HEX64_RE.match(value):
        return "0x" + value.lower()
    raise ValueError(f"{field_name} must be a 32-byte hex string (64 hex chars)")


def _require_prefixed_bytes32(value: Any, field_name: str, *, allow_zero: bool) -> str:
    """Strictly require `0x` + 64 hex characters."""
    if not isinstance(value, str) or not _BYTES32_RE.match(value):
        raise ValueError(f"{field_name} must match ^0x[0-9a-fA-F]{{64}}$")
    normalized = "0x" + value[2:].lower()
    if not allow_zero and normalized == ZERO_BYTES32:
        raise ValueError(f"{field_name} must not be the zero placeholder bytes32")
    return normalized


def _require_address(value: Any, field_name: str) -> str:
    """Strictly require `0x` + 40 hex characters."""
    if not isinstance(value, str) or not _ADDRESS_RE.match(value):
        raise ValueError(f"{field_name} must match ^0x[0-9a-fA-F]{{40}}$")
    return "0x" + value[2:].lower()


def _require_uint64(value: Any, field_name: str) -> int:
    """Strictly validate an integer in `[0, 2^64 - 1]` (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    if value < 0 or value > _UINT64_MAX:
        raise ValueError(f"{field_name} must fit in uint64 [0, {_UINT64_MAX}]")
    return value


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class PitGateAttestationPayload:
    """Typed payload for the canonical 6-field PitGate Base Sepolia EAS schema."""

    certificate_sha256: str
    model_id: str
    audit_status: str
    dataset_sha256: str
    audited_at_unix: int
    policy_version: str

    def __post_init__(self) -> None:
        normalized_cert = _normalize_bytes32(self.certificate_sha256, "certificate_sha256")
        object.__setattr__(self, "certificate_sha256", normalized_cert)

        _require_non_empty_str(self.model_id, "model_id")

        if self.audit_status not in _VALID_AUDIT_STATUSES:
            raise ValueError(
                f"audit_status must be one of {sorted(_VALID_AUDIT_STATUSES)}, got {self.audit_status!r}"
            )

        if not isinstance(self.dataset_sha256, str) or not _HEX64_RE.match(self.dataset_sha256):
            raise ValueError("dataset_sha256 must be a 64-character hex string")
        object.__setattr__(self, "dataset_sha256", self.dataset_sha256.lower())

        _require_uint64(self.audited_at_unix, "audited_at_unix")
        _require_non_empty_str(self.policy_version, "policy_version")

    def to_field_dict(self) -> dict[str, Any]:
        """Return exact EAS schema field-name mapping."""
        return {
            "certificateSha256": self.certificate_sha256,
            "modelId": self.model_id,
            "auditStatus": self.audit_status,
            "datasetSha256": self.dataset_sha256,
            "auditedAtUnix": self.audited_at_unix,
            "policyVersion": self.policy_version,
        }


def _encode_abi_string(value: str) -> bytes:
    """Encode a Solidity ABI dynamic `string` (32-byte length + 32-byte right-padded UTF-8)."""
    raw = value.encode("utf-8")
    length_word = len(raw).to_bytes(32, byteorder="big", signed=False)
    rem = len(raw) % 32
    pad = b"\x00" * ((32 - rem) % 32)
    return length_word + raw + pad


def encode_pitgate_attestation_data(payload: PitGateAttestationPayload) -> str:
    """Deterministically ABI-encode `(bytes32, string, string, string, uint64, string)`.

    Head layout (192 bytes = 6 x 32-byte slots):
    - Slot 0 (0..32):    `bytes32 certificateSha256`
    - Slot 1 (32..64):   offset to `string modelId`
    - Slot 2 (64..96):   offset to `string auditStatus`
    - Slot 3 (96..128):  offset to `string datasetSha256`
    - Slot 4 (128..160): `uint64 auditedAtUnix` (24 zero bytes + 8-byte big-endian)
    - Slot 5 (160..192): offset to `string policyVersion`
    """
    cert_bytes = bytes.fromhex(payload.certificate_sha256[2:])
    if len(cert_bytes) != 32:
        raise ValueError("certificate_sha256 must decode to exactly 32 bytes")

    enc_model = _encode_abi_string(payload.model_id)
    enc_status = _encode_abi_string(payload.audit_status)
    enc_dataset = _encode_abi_string(payload.dataset_sha256)
    enc_policy = _encode_abi_string(payload.policy_version)

    off_model = _ABI_HEAD_BYTES
    off_status = off_model + len(enc_model)
    off_dataset = off_status + len(enc_status)
    off_policy = off_dataset + len(enc_dataset)

    slot_0 = cert_bytes
    slot_1 = off_model.to_bytes(32, byteorder="big", signed=False)
    slot_2 = off_status.to_bytes(32, byteorder="big", signed=False)
    slot_3 = off_dataset.to_bytes(32, byteorder="big", signed=False)
    slot_4 = (b"\x00" * 24) + payload.audited_at_unix.to_bytes(8, byteorder="big", signed=False)
    slot_5 = off_policy.to_bytes(32, byteorder="big", signed=False)

    encoded = (
        slot_0
        + slot_1
        + slot_2
        + slot_3
        + slot_4
        + slot_5
        + enc_model
        + enc_status
        + enc_dataset
        + enc_policy
    )
    return "0x" + encoded.hex()


def _decode_abi_string_at(raw: bytes, offset: int, field_name: str) -> tuple[str, int]:
    """Fail-closed decoder for a canonical Solidity ABI `string` at `offset`."""
    total_len = len(raw)
    if offset < _ABI_HEAD_BYTES or offset + 32 > total_len or (offset % 32) != 0:
        raise ValueError(f"Invalid ABI offset for {field_name}: {offset}")

    byte_len = int.from_bytes(raw[offset : offset + 32], byteorder="big", signed=False)
    rem = byte_len % 32
    pad_len = (32 - rem) % 32
    padded_len = byte_len + pad_len
    data_start = offset + 32
    data_end = data_start + byte_len
    chunk_end = data_start + padded_len

    if chunk_end > total_len:
        raise ValueError(
            f"ABI string {field_name} exceeds buffer bounds (end={chunk_end}, len={total_len})"
        )

    padding = raw[data_end:chunk_end]
    if any(b != 0 for b in padding):
        raise ValueError(f"Non-zero ABI padding detected in {field_name}")

    try:
        decoded = raw[data_start:data_end].decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in ABI string {field_name}") from exc

    return decoded, chunk_end


def decode_pitgate_attestation_data(encoded_data: str | bytes) -> PitGateAttestationPayload:
    """Strictly decode and validate ABI-encoded PitGate EAS attestation data.

    Fail-closed on:
    - Malformed hex or non-32-byte-aligned buffers shorter than 192 bytes.
    - Non-zero upper 24 bytes in the `uint64 auditedAtUnix` slot.
    - Out-of-bounds, overlapping, non-canonical, or non-32-byte-aligned offsets.
    - Non-zero trailing padding bytes in any dynamic string or trailing garbage bytes.
    - Invalid UTF-8 or invalid domain field values.
    """
    if isinstance(encoded_data, str):
        if not encoded_data.startswith("0x"):
            raise ValueError("ABI encoded data string must start with '0x'")
        hex_body = encoded_data[2:]
        if len(hex_body) == 0 or (len(hex_body) % 2) != 0:
            raise ValueError("ABI encoded data hex must have non-zero even length")
        try:
            raw = bytes.fromhex(hex_body)
        except ValueError as exc:
            raise ValueError("ABI encoded data contains invalid hex characters") from exc
    elif isinstance(encoded_data, (bytes, bytearray)):
        raw = bytes(encoded_data)
    else:
        raise ValueError("encoded_data must be a 0x-prefixed hex string or bytes")

    if len(raw) < _ABI_HEAD_BYTES or (len(raw) % 32) != 0:
        raise ValueError(
            f"ABI encoded data must be >= {_ABI_HEAD_BYTES} bytes and 32-byte aligned, got {len(raw)}"
        )

    cert_sha256 = "0x" + raw[0:32].hex()
    off_model = int.from_bytes(raw[32:64], byteorder="big", signed=False)
    off_status = int.from_bytes(raw[64:96], byteorder="big", signed=False)
    off_dataset = int.from_bytes(raw[96:128], byteorder="big", signed=False)

    # Strict uint64 check: upper 24 bytes must be all zeros
    if any(b != 0 for b in raw[128:152]):
        raise ValueError("uint64 auditedAtUnix violates upper 24 zero-byte invariant")
    audited_at_unix = int.from_bytes(raw[152:160], byteorder="big", signed=False)

    off_policy = int.from_bytes(raw[160:192], byteorder="big", signed=False)

    if off_model != _ABI_HEAD_BYTES:
        raise ValueError(
            f"Non-canonical offset for modelId: expected {_ABI_HEAD_BYTES}, got {off_model}"
        )
    model_id, next_off = _decode_abi_string_at(raw, off_model, "modelId")

    if off_status != next_off:
        raise ValueError(
            f"Non-canonical offset for auditStatus: expected {next_off}, got {off_status}"
        )
    audit_status, next_off = _decode_abi_string_at(raw, off_status, "auditStatus")

    if off_dataset != next_off:
        raise ValueError(
            f"Non-canonical offset for datasetSha256: expected {next_off}, got {off_dataset}"
        )
    dataset_sha256, next_off = _decode_abi_string_at(raw, off_dataset, "datasetSha256")

    if off_policy != next_off:
        raise ValueError(
            f"Non-canonical offset for policyVersion: expected {next_off}, got {off_policy}"
        )
    policy_version, final_end = _decode_abi_string_at(raw, off_policy, "policyVersion")

    if final_end != len(raw):
        raise ValueError(
            f"Trailing garbage bytes after ABI tail: expected {final_end}, got {len(raw)}"
        )

    return PitGateAttestationPayload(
        certificate_sha256=cert_sha256,
        model_id=model_id,
        audit_status=audit_status,
        dataset_sha256=dataset_sha256,
        audited_at_unix=audited_at_unix,
        policy_version=policy_version,
    )


def payload_from_certificate(
    certificate: AuditCertificate | dict[str, Any],
    *,
    dataset_sha256: str | None = None,
    policy_version: str | None = None,
) -> PitGateAttestationPayload:
    """Verify a canonical PitGate `AuditCertificate` and convert it to an EAS payload.

    Fail-closed if `verify_certificate_signature` fails.
    """
    cert = (
        certificate
        if isinstance(certificate, AuditCertificate)
        else AuditCertificate.model_validate(certificate)
    )
    if not verify_certificate_signature(cert):
        raise ValueError(
            f"AuditCertificate canonical SHA-256 verification failed for model_id={cert.model_id!r}"
        )

    resolved_dataset_sha = dataset_sha256 if dataset_sha256 is not None else cert.artifact_sha256
    resolved_policy_version = (
        policy_version
        if policy_version is not None
        else f"v{cert.certificate_version}:{cert.policy_sha256[:16]}"
    )
    audited_at_unix = int(cert.issued_at_utc.astimezone(timezone.utc).timestamp())

    return PitGateAttestationPayload(
        certificate_sha256="0x" + cert.certificate_sha256,
        model_id=cert.model_id,
        audit_status=cert.status,
        dataset_sha256=resolved_dataset_sha,
        audited_at_unix=audited_at_unix,
        policy_version=resolved_policy_version,
    )


def load_real_market_audit_reference(
    audit_md_path: Path | str | None = None,
    *,
    experiment_id: str = "exp4_honest_causal",
) -> PitGateAttestationPayload:
    """Extract verified real-market hashes & verdict directly from `REAL_MARKET_AUDIT.md`.

    Fail-closed if the markdown file or any required provenance hash/field is missing.
    Never fabricates hashes or timestamps.
    """
    path = Path(audit_md_path) if audit_md_path is not None else (_REPO_ROOT / "REAL_MARKET_AUDIT.md")
    if not path.is_file():
        raise ValueError(f"Real-market audit report not found at {path}")

    content = path.read_text(encoding="utf-8")

    ts_match = re.search(
        r"\|\s*\*\*Audit Generated \(UTC\)\*\*\s*\|\s*`([^`]+)`\s*\|",
        content,
    )
    if not ts_match:
        raise ValueError("Missing 'Audit Generated (UTC)' timestamp in REAL_MARKET_AUDIT.md")
    try:
        audited_dt = datetime.fromisoformat(ts_match.group(1).strip())
    except ValueError as exc:
        raise ValueError("Invalid ISO-8601 timestamp in REAL_MARKET_AUDIT.md") from exc
    if audited_dt.tzinfo is None:
        audited_dt = audited_dt.replace(tzinfo=timezone.utc)
    audited_at_unix = int(audited_dt.astimezone(timezone.utc).timestamp())

    dataset_match = re.search(
        r"\|\s*\*\*Dataset Parquet SHA-256\*\*\s*\|\s*`([0-9a-fA-F]{64})`\s*\|",
        content,
    )
    if not dataset_match:
        raise ValueError("Missing valid 'Dataset Parquet SHA-256' in REAL_MARKET_AUDIT.md")
    dataset_sha256 = dataset_match.group(1).lower()

    policy_match = re.search(
        r"\|\s*\*\*Audit Policy SHA-256\*\*\s*\|\s*`([0-9a-fA-F]{64})`\s*\|",
        content,
    )
    if not policy_match:
        raise ValueError("Missing valid 'Audit Policy SHA-256' in REAL_MARKET_AUDIT.md")
    policy_sha256 = policy_match.group(1).lower()

    exp_pattern = re.compile(
        rf"^\|\s*[^|]*`{re.escape(experiment_id)}`[^|]*\|\s*`(APPROVED|REJECTED)`\s*\|"
        r"(?:[^|]*\|){9}\s*`([0-9a-fA-F]{64})`\s*\|",
        re.MULTILINE,
    )
    exp_match = exp_pattern.search(content)
    if not exp_match:
        raise ValueError(
            f"Missing experiment row or valid certificate_sha256 for {experiment_id!r} in {path.name}"
        )

    audit_status = exp_match.group(1)
    cert_sha256 = exp_match.group(2).lower()

    return PitGateAttestationPayload(
        certificate_sha256="0x" + cert_sha256,
        model_id=f"hyperliquid-4h-{experiment_id}",
        audit_status=audit_status,
        dataset_sha256=dataset_sha256,
        audited_at_unix=audited_at_unix,
        policy_version=f"v0.1:{policy_sha256[:16]}",
    )


def build_easscan_form_fields(payload: PitGateAttestationPayload) -> dict[str, Any]:
    """Build browser-ready `base-sepolia.easscan.org` schema & attestation form values."""
    field_values = payload.to_field_dict()
    encoded_data = encode_pitgate_attestation_data(payload)
    ordered_fields = [
        {"name": name, "type": sol_type, "value": field_values[name]}
        for sol_type, name in PITGATE_EAS_SCHEMA_FIELDS
    ]
    return {
        "status": "UNSIGNED_DRAFT",
        "network": BASE_SEPOLIA_NETWORK_NAME,
        "chainId": BASE_SEPOLIA_CHAIN_ID,
        "easContract": BASE_SEPOLIA_EAS_CONTRACT,
        "schemaRegistryContract": BASE_SEPOLIA_SCHEMA_REGISTRY,
        "easscanBaseUrl": BASE_SEPOLIA_EASSCAN_BASE_URL,
        "easscanCreateSchemaUrl": f"{BASE_SEPOLIA_EASSCAN_BASE_URL}/schema/create",
        "schema": PITGATE_EAS_SCHEMA,
        "revocable": True,
        "fields": ordered_fields,
        "encodedData": encoded_data,
    }


def _deterministic_offchain_salt(payload: PitGateAttestationPayload) -> str:
    seed = f"pitgate-eas-offchain-v2:{payload.certificate_sha256}:{payload.model_id}:{payload.audited_at_unix}"
    return "0x" + hashlib.sha256(seed.encode("utf-8")).hexdigest()


def build_eip712_offchain_draft(
    payload: PitGateAttestationPayload,
    *,
    schema_uid: str = ZERO_BYTES32,
    recipient: str = ZERO_ADDRESS,
    expiration_time: int = 0,
    revocable: bool = True,
    ref_uid: str = ZERO_BYTES32,
    salt: str | None = None,
) -> dict[str, Any]:
    """Build an unsigned standard EAS Off-Chain v2 EIP-712 typed-data JSON draft.

    Never fabricates a real `schemaUid` or `attestationUid`; defaults `schema` to
    `0x00...00` placeholder and tags the output with `status = "UNSIGNED_DRAFT"`.
    """
    norm_schema = _require_prefixed_bytes32(schema_uid, "schema_uid", allow_zero=True)
    norm_recipient = _require_address(recipient, "recipient")
    norm_expiration = _require_uint64(expiration_time, "expiration_time")
    if not isinstance(revocable, bool):
        raise ValueError("revocable must be a boolean")
    norm_ref_uid = _require_prefixed_bytes32(ref_uid, "ref_uid", allow_zero=True)
    norm_salt = (
        _deterministic_offchain_salt(payload)
        if salt is None
        else _require_prefixed_bytes32(salt, "salt", allow_zero=True)
    )
    encoded_data = encode_pitgate_attestation_data(payload)

    return {
        "status": "UNSIGNED_DRAFT",
        "signingMode": "BROWSER_METAMASK_ONLY",
        "primaryType": "Attest",
        "domain": {
            "name": EAS_OFFCHAIN_DOMAIN_NAME,
            "version": EAS_OFFCHAIN_DOMAIN_VERSION,
            "chainId": BASE_SEPOLIA_CHAIN_ID,
            "verifyingContract": BASE_SEPOLIA_EAS_CONTRACT,
        },
        "types": EAS_OFFCHAIN_ATTEST_TYPES,
        "message": {
            "version": EAS_OFFCHAIN_VERSION,
            "schema": norm_schema,
            "recipient": norm_recipient,
            "time": payload.audited_at_unix,
            "expirationTime": norm_expiration,
            "revocable": revocable,
            "refUID": norm_ref_uid,
            "data": encoded_data,
            "salt": norm_salt,
        },
    }


@dataclass(frozen=True)
class EASVerificationResult:
    """Result of cold-start offline verification of a recorded EAS attestation."""

    valid: bool
    errors: tuple[str, ...]
    decoded_payload: PitGateAttestationPayload | None = None


def verify_eas_record(
    record: dict[str, Any],
    *,
    expected_certificate_sha256: str | None = None,
    certificate: AuditCertificate | dict[str, Any] | None = None,
) -> EASVerificationResult:
    """Cold-start offline verifier for a recorded Base Sepolia EAS attestation.

    Validates `schemaUid`, `attestationUid`, `certificateSha256`, `easscanUrl`,
    and `encodedData` without any network calls or RPC access (fail-closed).
    """
    errors: list[str] = []
    if not isinstance(record, dict):
        return EASVerificationResult(valid=False, errors=("record must be a dict",))

    schema_uid: str | None = None
    try:
        schema_uid = _require_prefixed_bytes32(
            record.get("schemaUid"), "schemaUid", allow_zero=False
        )
    except ValueError as exc:
        errors.append(str(exc))

    attestation_uid: str | None = None
    try:
        attestation_uid = _require_prefixed_bytes32(
            record.get("attestationUid"), "attestationUid", allow_zero=False
        )
    except ValueError as exc:
        errors.append(str(exc))

    record_cert_sha: str | None = None
    try:
        record_cert_sha = _require_prefixed_bytes32(
            record.get("certificateSha256"), "certificateSha256", allow_zero=False
        )
    except ValueError as exc:
        errors.append(str(exc))

    # Optional chainId / easContract sanity checks when present
    if "chainId" in record and record["chainId"] != BASE_SEPOLIA_CHAIN_ID:
        errors.append(
            f"chainId must be {BASE_SEPOLIA_CHAIN_ID} (Base Sepolia), got {record['chainId']!r}"
        )
    if "easContract" in record:
        try:
            contract = _require_address(record["easContract"], "easContract")
            if contract != BASE_SEPOLIA_EAS_CONTRACT.lower():
                errors.append(
                    f"easContract must be {BASE_SEPOLIA_EAS_CONTRACT}, got {record['easContract']!r}"
                )
        except ValueError as exc:
            errors.append(str(exc))

    # Strict Base Sepolia EASScan URL validation
    easscan_url = record.get("easscanUrl")
    if not isinstance(easscan_url, str) or not easscan_url:
        errors.append("easscanUrl must be a non-empty string")
    else:
        parsed = urlparse(easscan_url)
        if parsed.scheme != "https" or parsed.netloc.lower() != BASE_SEPOLIA_EASSCAN_HOST:
            errors.append(
                f"easscanUrl must target https://{BASE_SEPOLIA_EASSCAN_HOST}, got {easscan_url!r}"
            )
        elif parsed.query or parsed.fragment:
            errors.append("easscanUrl must not contain query parameters or fragments")
        elif attestation_uid is not None:
            expected_path = f"/attestation/view/{attestation_uid}"
            if parsed.path.lower() != expected_path:
                errors.append(
                    f"easscanUrl path must be {expected_path}, got {parsed.path!r}"
                )

    # Strict ABI decode of encodedData
    decoded: PitGateAttestationPayload | None = None
    encoded_data = record.get("encodedData")
    if encoded_data is None:
        errors.append("encodedData is required")
    else:
        try:
            decoded = decode_pitgate_attestation_data(encoded_data)
        except ValueError as exc:
            errors.append(f"encodedData ABI decode failed: {exc}")

    # Cross-check certificateSha256 consistency
    if decoded is not None and record_cert_sha is not None:
        if decoded.certificate_sha256 != record_cert_sha:
            errors.append(
                "certificateSha256 mismatch between record and ABI-decoded encodedData"
            )

    if expected_certificate_sha256 is not None:
        try:
            expected_norm = _normalize_bytes32(
                expected_certificate_sha256, "expected_certificate_sha256"
            )
            if record_cert_sha is not None and record_cert_sha != expected_norm:
                errors.append("record certificateSha256 does not match expected_certificate_sha256")
            if decoded is not None and decoded.certificate_sha256 != expected_norm:
                errors.append("decoded certificateSha256 does not match expected_certificate_sha256")
        except ValueError as exc:
            errors.append(str(exc))

    if certificate is not None:
        try:
            cert_payload = payload_from_certificate(certificate)
            if decoded is not None:
                if decoded.certificate_sha256 != cert_payload.certificate_sha256:
                    errors.append("decoded certificateSha256 does not match verified AuditCertificate")
                if decoded.model_id != cert_payload.model_id:
                    errors.append("decoded modelId does not match verified AuditCertificate")
                if decoded.audit_status != cert_payload.audit_status:
                    errors.append("decoded auditStatus does not match verified AuditCertificate")
        except Exception as exc:
            errors.append(f"AuditCertificate verification failed: {exc}")

    # Touch schema_uid so linters see it is validated
    _ = schema_uid

    return EASVerificationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        decoded_payload=decoded if len(errors) == 0 else None,
    )
