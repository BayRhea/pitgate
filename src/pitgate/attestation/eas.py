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
_UINT256_MAX: int = (1 << 256) - 1
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BYTES32_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
_ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_VALID_AUDIT_STATUSES = frozenset({"APPROVED", "REJECTED"})

# ---------------------------------------------------------------------------
# Pure Python Ethereum Keccak-256 (0x01 padding; NOT NIST SHA3-256 0x06)
# ---------------------------------------------------------------------------
_MASK64: int = (1 << 64) - 1
_KECCAK_RC: tuple[int, ...] = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
)
_KECCAK_ROTATIONS: tuple[tuple[int, ...], ...] = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)


def _rotl64(value: int, shift: int) -> int:
    if shift == 0:
        return value
    return ((value << shift) | (value >> (64 - shift))) & _MASK64


def _keccak_f1600(state: list[int]) -> None:
    """In-place 24-round Keccak-f[1600] permutation on 25 uint64 lanes (index = x + 5*y)."""
    for rc in _KECCAK_RC:
        # Theta
        c = [
            state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20]
            for x in range(5)
        ]
        d = [c[(x - 1) % 5] ^ _rotl64(c[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            dx = d[x]
            state[x] ^= dx
            state[x + 5] ^= dx
            state[x + 10] ^= dx
            state[x + 15] ^= dx
            state[x + 20] ^= dx

        # Rho and Pi
        b = [0] * 25
        for x in range(5):
            for y in range(5):
                b[y + 5 * ((2 * x + 3 * y) % 5)] = _rotl64(
                    state[x + 5 * y], _KECCAK_ROTATIONS[x][y]
                )

        # Chi
        for y in range(5):
            row = 5 * y
            b0, b1, b2, b3, b4 = (
                b[row],
                b[row + 1],
                b[row + 2],
                b[row + 3],
                b[row + 4],
            )
            state[row] = b0 ^ ((~b1 & _MASK64) & b2)
            state[row + 1] = b1 ^ ((~b2 & _MASK64) & b3)
            state[row + 2] = b2 ^ ((~b3 & _MASK64) & b4)
            state[row + 3] = b3 ^ ((~b4 & _MASK64) & b0)
            state[row + 4] = b4 ^ ((~b0 & _MASK64) & b1)

        # Iota
        state[0] ^= rc


def keccak256(data: bytes | bytearray | memoryview) -> bytes:
    """Compute Ethereum-standard Keccak-256 (rate=136 bytes, 0x01 pad10*1)."""
    raw = bytes(data)
    rate = 136
    rem = len(raw) % rate
    pad_len = rate - rem
    if pad_len == 1:
        padded = raw + b"\x81"
    else:
        padded = raw + b"\x01" + (b"\x00" * (pad_len - 2)) + b"\x80"

    state = [0] * 25
    for offset in range(0, len(padded), rate):
        block = padded[offset : offset + rate]
        for lane_idx in range(17):  # 136 / 8 = 17 lanes
            lane = int.from_bytes(
                block[lane_idx * 8 : (lane_idx + 1) * 8],
                byteorder="little",
                signed=False,
            )
            state[lane_idx] ^= lane
        _keccak_f1600(state)

    out = bytearray()
    for lane_idx in range(4):  # 32 bytes = 4 lanes
        out.extend(state[lane_idx].to_bytes(8, byteorder="little", signed=False))
    return bytes(out)


def keccak256_hex(data: bytes | bytearray | memoryview) -> str:
    """Return `0x`-prefixed lowercase hex digest of Ethereum Keccak-256."""
    return "0x" + keccak256(data).hex()


def function_selector(signature: str) -> str:
    """Derive 4-byte Solidity function selector (`0x` + 8 hex chars) via Keccak-256."""
    return "0x" + keccak256(signature.encode("utf-8"))[:4].hex()


def event_topic(signature: str) -> str:
    """Derive 32-byte Solidity event topic0 (`0x` + 64 hex chars) via Keccak-256."""
    return keccak256_hex(signature.encode("utf-8"))


# Canonical EAS function & event signatures (derived directly from verified Keccak-256)
EAS_REGISTER_SIGNATURE: str = "register(string,address,bool)"
EAS_ATTEST_SIGNATURE: str = "attest((bytes32,(address,uint64,bool,bytes32,bytes,uint256)))"
EAS_GET_SCHEMA_SIGNATURE: str = "getSchema(bytes32)"
EAS_ATTESTED_EVENT_SIGNATURE: str = "Attested(address,address,bytes32,bytes32)"

EAS_REGISTER_SELECTOR: str = function_selector(EAS_REGISTER_SIGNATURE)
EAS_ATTEST_SELECTOR: str = function_selector(EAS_ATTEST_SIGNATURE)
EAS_GET_SCHEMA_SELECTOR: str = function_selector(EAS_GET_SCHEMA_SIGNATURE)
EAS_ATTESTED_EVENT_TOPIC: str = event_topic(EAS_ATTESTED_EVENT_SIGNATURE)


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


def _require_uint256(value: Any, field_name: str) -> int:
    """Strictly validate an integer in `[0, 2^256 - 1]` (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    if value < 0 or value > _UINT256_MAX:
        raise ValueError(f"{field_name} must fit in uint256 [0, {_UINT256_MAX}]")
    return value


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _encode_abi_bytes(raw: bytes) -> bytes:
    """Encode a Solidity ABI dynamic `bytes` (32-byte length + 32-byte right-padded data)."""
    length_word = len(raw).to_bytes(32, byteorder="big", signed=False)
    rem = len(raw) % 32
    pad = b"\x00" * ((32 - rem) % 32)
    return length_word + raw + pad


def compute_eas_schema_uid(
    schema: str = PITGATE_EAS_SCHEMA,
    resolver: str = ZERO_ADDRESS,
    revocable: bool = True,
) -> str:
    """Compute deterministic EAS `schemaUID = keccak256(abi.encodePacked(schema, resolver, revocable))`.

    Matches `SchemaRegistry._getUID(SchemaRecord)` in Ethereum Attestation Service:
    `utf8(schema) + 20-byte resolver + 1-byte revocable (0x01 or 0x00)`.
    """
    _require_non_empty_str(schema, "schema")
    norm_resolver = _require_address(resolver, "resolver")
    if not isinstance(revocable, bool):
        raise ValueError("revocable must be a boolean")
    packed = (
        schema.encode("utf-8")
        + bytes.fromhex(norm_resolver[2:])
        + (b"\x01" if revocable else b"\x00")
    )
    return keccak256_hex(packed)


PITGATE_EAS_SCHEMA_UID: str = compute_eas_schema_uid(
    PITGATE_EAS_SCHEMA, ZERO_ADDRESS, True
)


def build_register_schema_calldata(
    schema: str = PITGATE_EAS_SCHEMA,
    resolver: str = ZERO_ADDRESS,
    revocable: bool = True,
) -> str:
    """Build ABI calldata for `SchemaRegistry.register(string,address,bool)` (`0x60d7a278`).

    Layout after 4-byte selector:
    - Word 0: `0x60` (96-byte offset to dynamic `string schema`)
    - Word 1: `address resolver` (left-padded with 12 zero bytes)
    - Word 2: `bool revocable` (31 zero bytes + 0x01/0x00)
    - Tail:   `uint256 len(schema)` + right-padded UTF-8 bytes
    """
    _require_non_empty_str(schema, "schema")
    norm_resolver = _require_address(resolver, "resolver")
    if not isinstance(revocable, bool):
        raise ValueError("revocable must be a boolean")

    word_0 = (96).to_bytes(32, byteorder="big", signed=False)
    word_1 = (b"\x00" * 12) + bytes.fromhex(norm_resolver[2:])
    word_2 = (b"\x00" * 31) + (b"\x01" if revocable else b"\x00")
    tail = _encode_abi_bytes(schema.encode("utf-8"))
    return EAS_REGISTER_SELECTOR + (word_0 + word_1 + word_2 + tail).hex()


def build_get_schema_calldata(schema_uid: str = PITGATE_EAS_SCHEMA_UID) -> str:
    """Build ABI calldata for `SchemaRegistry.getSchema(bytes32)` (`0xa2ea7c6e`)."""
    norm_uid = _require_prefixed_bytes32(schema_uid, "schema_uid", allow_zero=False)
    return EAS_GET_SCHEMA_SELECTOR + norm_uid[2:]


def build_attest_calldata(
    payload: PitGateAttestationPayload | None = None,
    *,
    schema_uid: str = PITGATE_EAS_SCHEMA_UID,
    encoded_data: str | None = None,
    recipient: str = ZERO_ADDRESS,
    expiration_time: int = 0,
    revocable: bool = True,
    ref_uid: str = ZERO_BYTES32,
    value: int = 0,
) -> str:
    """Build ABI calldata for `EAS.attest((bytes32,(address,uint64,bool,bytes32,bytes,uint256)))` (`0xf17325e7`).

    Layout after 4-byte selector:
    - Word 0: `0x20` (outer dynamic tuple `AttestationRequest` offset)
    - Word 1: `bytes32 schema`
    - Word 2: `0x40` (inner dynamic tuple `AttestationRequestData` offset relative to Word 1)
    - Word 3: `address recipient`
    - Word 4: `uint64 expirationTime`
    - Word 5: `bool revocable`
    - Word 6: `bytes32 refUID`
    - Word 7: `0xc0` (`bytes data` offset relative to Word 3)
    - Word 8: `uint256 value`
    - Tail:   `uint256 len(data)` + right-padded `data` bytes
    """
    norm_schema = _require_prefixed_bytes32(schema_uid, "schema_uid", allow_zero=False)
    norm_recipient = _require_address(recipient, "recipient")
    norm_expiration = _require_uint64(expiration_time, "expiration_time")
    if not isinstance(revocable, bool):
        raise ValueError("revocable must be a boolean")
    norm_ref_uid = _require_prefixed_bytes32(ref_uid, "ref_uid", allow_zero=True)
    norm_value = _require_uint256(value, "value")

    if payload is not None:
        derived_hex = encode_pitgate_attestation_data(payload)
        if encoded_data is not None and encoded_data.lower() != derived_hex.lower():
            raise ValueError("encoded_data does not match provided payload")
        data_hex = derived_hex
    elif encoded_data is not None:
        if not isinstance(encoded_data, str) or not encoded_data.startswith("0x"):
            raise ValueError("encoded_data must be a 0x-prefixed hex string")
        data_hex = encoded_data
    else:
        raise ValueError("Either payload or encoded_data must be provided")

    try:
        data_bytes = bytes.fromhex(data_hex[2:])
    except ValueError as exc:
        raise ValueError("encoded_data contains invalid hex characters") from exc

    word_0 = (0x20).to_bytes(32, byteorder="big", signed=False)
    word_1 = bytes.fromhex(norm_schema[2:])
    word_2 = (0x40).to_bytes(32, byteorder="big", signed=False)
    word_3 = (b"\x00" * 12) + bytes.fromhex(norm_recipient[2:])
    word_4 = (b"\x00" * 24) + norm_expiration.to_bytes(8, byteorder="big", signed=False)
    word_5 = (b"\x00" * 31) + (b"\x01" if revocable else b"\x00")
    word_6 = bytes.fromhex(norm_ref_uid[2:])
    word_7 = (0xC0).to_bytes(32, byteorder="big", signed=False)
    word_8 = norm_value.to_bytes(32, byteorder="big", signed=False)
    tail = _encode_abi_bytes(data_bytes)

    body = (
        word_0
        + word_1
        + word_2
        + word_3
        + word_4
        + word_5
        + word_6
        + word_7
        + word_8
        + tail
    )
    return EAS_ATTEST_SELECTOR + body.hex()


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
