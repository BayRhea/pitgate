/**
 * Pure TypeScript Solidity ABI encoder & Base Sepolia EAS constants.
 *
 * Design guarantees:
 * - Zero external Web3/npm dependencies (no ethers, viem, web3).
 * - Zero private keys: builds unsigned calldata for browser EIP-1193 signing only.
 * - Exact byte-for-byte parity with `src/pitgate/attestation/eas.py`.
 */

export const BASE_SEPOLIA_CHAIN_ID = 84532;
export const BASE_SEPOLIA_CHAIN_ID_HEX = "0x14a34";
export const BASE_SEPOLIA_NETWORK_NAME = "Base Sepolia";
export const BASE_SEPOLIA_RPC_URL = "https://sepolia.base.org";
export const BASE_SEPOLIA_EAS_CONTRACT =
  "0x4200000000000000000000000000000000000021";
export const BASE_SEPOLIA_SCHEMA_REGISTRY =
  "0x4200000000000000000000000000000000000020";
export const BASE_SEPOLIA_EASSCAN_BASE_URL =
  "https://base-sepolia.easscan.org";
export const BASE_SEPOLIA_BASESCAN_BASE_URL = "https://sepolia.basescan.org";

export const ZERO_ADDRESS = "0x0000000000000000000000000000000000000000";
export const ZERO_BYTES32 =
  "0x0000000000000000000000000000000000000000000000000000000000000000";

export const PITGATE_EAS_SCHEMA =
  "bytes32 certificateSha256, string modelId, string auditStatus, string datasetSha256, uint64 auditedAtUnix, string policyVersion";

// Derived via verified Ethereum Keccak-256 (`src/pitgate/attestation/eas.py`)
export const EAS_REGISTER_SELECTOR = "0x60d7a278";
export const EAS_ATTEST_SELECTOR = "0xf17325e7";
export const EAS_GET_SCHEMA_SELECTOR = "0xa2ea7c6e";
export const EAS_ATTESTED_EVENT_TOPIC =
  "0x8bf46bf4cfd674fa735a3d63ec1c9ad4153f033c290341f3a588b75685141b35";

// keccak256(abi.encodePacked(PITGATE_EAS_SCHEMA, ZERO_ADDRESS, true))
export const PITGATE_EAS_SCHEMA_UID =
  "0x876a8ad34df22093efe2f18c1c2ac839a54053bca55e5b90c475e2c5d42dfbf1";

export interface PitGateEasPayload {
  readonly certificateSha256: string;
  readonly modelId: string;
  readonly auditStatus: "APPROVED" | "REJECTED";
  readonly datasetSha256: string;
  readonly auditedAtUnix: number;
  readonly policyVersion: string;
}

export interface EasCertificateLike {
  readonly certificate_sha256: string;
  readonly model_id: string;
  readonly status: string;
  readonly artifact_sha256?: string;
  readonly issued_at_utc?: string;
  readonly policy_sha256?: string;
  readonly certificate_version?: string;
}

export interface EthereumLog {
  readonly address: string;
  readonly topics: readonly string[];
  readonly data: string;
}

export interface EthereumTransactionReceipt {
  readonly transactionHash: string;
  readonly status?: string;
  readonly blockNumber?: string;
  readonly logs?: readonly EthereumLog[];
}

export interface EthereumRequestArguments {
  readonly method: string;
  readonly params?: readonly unknown[];
}

export interface EthereumProvider {
  request(args: EthereumRequestArguments): Promise<unknown>;
  on?(event: string, listener: (...args: unknown[]) => void): void;
  removeListener?(event: string, listener: (...args: unknown[]) => void): void;
}

export interface ConfirmedEasAttestationRecord {
  readonly status: "CONFIRMED_ONCHAIN";
  readonly network: string;
  readonly chainId: number;
  readonly easContract: string;
  readonly schemaRegistryContract: string;
  readonly schemaIndex: number;
  readonly schemaUid: string;
  readonly schemaCreatorNote: string;
  readonly resolver: string;
  readonly revocable: boolean;
  readonly trustBoundaryNote: string;
  readonly attestationUid: string;
  readonly txHash: string;
  readonly certificateSha256: string;
  readonly modelId: string;
  readonly auditStatus: "APPROVED" | "REJECTED";
  readonly datasetSha256: string;
  readonly auditedAtUnix: number;
  readonly policyVersion: string;
  readonly easscanUrl: string;
  readonly easscanSchemaUrl: string;
  readonly basescanTxUrl: string;
}

// Verified 4h Hyperliquid `exp4_honest_causal` reference from REAL_MARKET_AUDIT.md
export const REAL_MARKET_EXP4_PAYLOAD: PitGateEasPayload = {
  certificateSha256:
    "0x0b5b8ed7ad6eb064e7c448055397a7d5bb93610edecc80df5eaa96a48c3f2600",
  modelId: "hyperliquid-4h-exp4_honest_causal",
  auditStatus: "REJECTED",
  datasetSha256:
    "6ec88d1a4dc46183e467e0859729a54981af9468f8e021cbd6ac2d51babce3da",
  auditedAtUnix: 1797150091,
  policyVersion: "v0.1:d30145eff8240bff",
};

// Live confirmed Base Sepolia EAS attestation for the 4h Hyperliquid real-market audit
export const CONFIRMED_REAL_MARKET_4H_ATTESTATION: ConfirmedEasAttestationRecord =
  {
    status: "CONFIRMED_ONCHAIN",
    network: BASE_SEPOLIA_NETWORK_NAME,
    chainId: BASE_SEPOLIA_CHAIN_ID,
    easContract: BASE_SEPOLIA_EAS_CONTRACT,
    schemaRegistryContract: BASE_SEPOLIA_SCHEMA_REGISTRY,
    schemaIndex: 2891,
    schemaUid: PITGATE_EAS_SCHEMA_UID,
    schemaCreatorNote:
      "Schema #2891 creator 0xB42F... is the MetaMask: Gas Station 3 relayer (not a privileged PitGate authority).",
    resolver: ZERO_ADDRESS,
    revocable: true,
    trustBoundaryNote:
      "resolver=0x0000...0000 (no on-chain verifier contract) and revocable=true (attester-revocable). Independent off-chain canonical SHA-256 verification remains authoritative.",
    attestationUid:
      "0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa",
    txHash:
      "0x03543b6b821cc61915c8c6d727ac0a46684fdfb6e6d277beee345ecb9b823b97",
    certificateSha256: REAL_MARKET_EXP4_PAYLOAD.certificateSha256,
    modelId: REAL_MARKET_EXP4_PAYLOAD.modelId,
    auditStatus: REAL_MARKET_EXP4_PAYLOAD.auditStatus,
    datasetSha256: REAL_MARKET_EXP4_PAYLOAD.datasetSha256,
    auditedAtUnix: REAL_MARKET_EXP4_PAYLOAD.auditedAtUnix,
    policyVersion: REAL_MARKET_EXP4_PAYLOAD.policyVersion,
    easscanUrl:
      "https://base-sepolia.easscan.org/attestation/view/0xfb081c345909f53af96c16c41b70355f20597fbf158e040c187e3161819b1eaa",
    easscanSchemaUrl:
      "https://base-sepolia.easscan.org/schema/view/0x876a8ad34df22093efe2f18c1c2ac839a54053bca55e5b90c475e2c5d42dfbf1",
    basescanTxUrl:
      "https://sepolia.basescan.org/tx/0x03543b6b821cc61915c8c6d727ac0a46684fdfb6e6d277beee345ecb9b823b97",
  };

const HEX64_RE = /^[0-9a-fA-F]{64}$/;
const BYTES32_RE = /^0x[0-9a-fA-F]{64}$/;
const ADDRESS_RE = /^0x[0-9a-fA-F]{40}$/;

function bytesToHex(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i += 1) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}

function hexToBytes(hexWithPrefix: string): Uint8Array {
  if (!hexWithPrefix.startsWith("0x")) {
    throw new Error("Hex string must start with 0x");
  }
  const body = hexWithPrefix.slice(2);
  if (body.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(body)) {
    throw new Error("Invalid hex string");
  }
  const out = new Uint8Array(body.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = parseInt(body.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function encodeUintWord(value: number): string {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`Expected non-negative safe integer, got ${String(value)}`);
  }
  return value.toString(16).padStart(64, "0");
}

function encodeAddressWord(address: string): string {
  if (!ADDRESS_RE.test(address)) {
    throw new Error(`Invalid Ethereum address: ${address}`);
  }
  return address.slice(2).toLowerCase().padStart(64, "0");
}

function encodeBoolWord(flag: boolean): string {
  return (flag ? "1" : "0").padStart(64, "0");
}

function normalizeBytes32Hex(value: string, fieldName: string): string {
  if (BYTES32_RE.test(value)) {
    return value.slice(2).toLowerCase();
  }
  if (HEX64_RE.test(value)) {
    return value.toLowerCase();
  }
  throw new Error(`${fieldName} must be a 32-byte hex string`);
}

const UTF8_ENCODER = new TextEncoder();

function encodeDynamicBytes(raw: Uint8Array): string {
  const lenWord = encodeUintWord(raw.length);
  if (raw.length === 0) {
    return lenWord;
  }
  const rem = raw.length % 32;
  const padBytes = rem === 0 ? 0 : 32 - rem;
  return lenWord + bytesToHex(raw) + "00".repeat(padBytes);
}

function encodeDynamicString(value: string): string {
  // Always encode UTF-8 byte length (never UTF-16 code units); handles "" cleanly.
  const utf8 = UTF8_ENCODER.encode(value);
  return encodeDynamicBytes(utf8);
}

/**
 * Deterministically ABI-encode `(bytes32, string, string, string, uint64, string)`.
 * Matches `encode_pitgate_attestation_data` in `src/pitgate/attestation/eas.py`.
 */
export function encodePitgateAttestationData(
  payload: PitGateEasPayload
): string {
  const certWord = normalizeBytes32Hex(
    payload.certificateSha256,
    "certificateSha256"
  );
  if (!HEX64_RE.test(payload.datasetSha256)) {
    throw new Error("datasetSha256 must be a 64-character hex string");
  }
  const encModel = encodeDynamicString(payload.modelId);
  const encStatus = encodeDynamicString(payload.auditStatus);
  const encDataset = encodeDynamicString(payload.datasetSha256.toLowerCase());
  const encPolicy = encodeDynamicString(payload.policyVersion);

  const headBytes = 192; // 6 slots * 32 bytes
  const offModel = headBytes;
  const offStatus = offModel + encModel.length / 2;
  const offDataset = offStatus + encStatus.length / 2;
  const offPolicy = offDataset + encDataset.length / 2;

  return (
    "0x" +
    certWord +
    encodeUintWord(offModel) +
    encodeUintWord(offStatus) +
    encodeUintWord(offDataset) +
    encodeUintWord(payload.auditedAtUnix) +
    encodeUintWord(offPolicy) +
    encModel +
    encStatus +
    encDataset +
    encPolicy
  );
}

/**
 * Build calldata for `SchemaRegistry.register(string,address,bool)` (`0x60d7a278`).
 */
export function buildRegisterSchemaCalldata(
  schema: string = PITGATE_EAS_SCHEMA,
  resolver: string = ZERO_ADDRESS,
  revocable = true
): string {
  const word0 = encodeUintWord(0x60);
  const word1 = encodeAddressWord(resolver);
  const word2 = encodeBoolWord(revocable);
  const tail = encodeDynamicString(schema);
  return EAS_REGISTER_SELECTOR + word0 + word1 + word2 + tail;
}

/**
 * Build calldata for `SchemaRegistry.getSchema(bytes32)` (`0xa2ea7c6e`).
 */
export function buildGetSchemaCalldata(
  schemaUid: string = PITGATE_EAS_SCHEMA_UID
): string {
  const uidHex = normalizeBytes32Hex(schemaUid, "schemaUid");
  return EAS_GET_SCHEMA_SELECTOR + uidHex;
}

/**
 * Build calldata for `EAS.attest((bytes32,(address,uint64,bool,bytes32,bytes,uint256)))` (`0xf17325e7`).
 */
export function buildAttestCalldata(
  payload: PitGateEasPayload,
  schemaUid: string = PITGATE_EAS_SCHEMA_UID,
  recipient: string = ZERO_ADDRESS,
  expirationTime = 0,
  revocable = true,
  refUid: string = ZERO_BYTES32,
  value = 0
): string {
  const schemaHex = normalizeBytes32Hex(schemaUid, "schemaUid");
  if ("0x" + schemaHex === ZERO_BYTES32) {
    throw new Error("schemaUid must not be zero bytes32");
  }
  const refHex = normalizeBytes32Hex(refUid, "refUid");
  const encodedDataHex = encodePitgateAttestationData(payload);
  const dataBytes = hexToBytes(encodedDataHex);

  const word0 = encodeUintWord(0x20); // outer AttestationRequest dynamic tuple offset
  const word1 = schemaHex; // bytes32 schema
  const word2 = encodeUintWord(0x40); // inner AttestationRequestData offset
  const word3 = encodeAddressWord(recipient); // address recipient
  const word4 = encodeUintWord(expirationTime); // uint64 expirationTime
  const word5 = encodeBoolWord(revocable); // bool revocable
  const word6 = refHex; // bytes32 refUID
  const word7 = encodeUintWord(0xc0); // bytes data offset
  const word8 = encodeUintWord(value); // uint256 value
  const tail = encodeDynamicBytes(dataBytes);

  return (
    EAS_ATTEST_SELECTOR +
    word0 +
    word1 +
    word2 +
    word3 +
    word4 +
    word5 +
    word6 +
    word7 +
    word8 +
    tail
  );
}

/**
 * Decode `SchemaRecord.uid` from `SchemaRegistry.getSchema(bytes32)` `eth_call` output.
 * Because `SchemaRecord` contains dynamic `string schema`, Word 0 is the `0x20` tuple
 * offset and Word 1 (`0x` + slice(66, 130)) is the actual `bytes32 uid`.
 */
export function parseGetSchemaResultUid(ethCallResult: string): string | null {
  if (
    typeof ethCallResult !== "string" ||
    !ethCallResult.startsWith("0x") ||
    ethCallResult.length < 130
  ) {
    return null;
  }
  const uidHex = ethCallResult.slice(66, 130).toLowerCase();
  if (!HEX64_RE.test(uidHex)) {
    return null;
  }
  return "0x" + uidHex;
}

/**
 * Strictly verify that `SchemaRegistry.getSchema(bytes32)` returned Word 1 equal
 * to `expectedSchemaUid` (not merely non-zero, and never `ZERO_BYTES32`).
 */
export function isSchemaRegisteredOnChain(
  ethCallResult: string,
  expectedSchemaUid: string = PITGATE_EAS_SCHEMA_UID
): boolean {
  const expectedNorm =
    "0x" + normalizeBytes32Hex(expectedSchemaUid, "expectedSchemaUid");
  if (expectedNorm === ZERO_BYTES32) {
    return false;
  }
  const word1 = parseGetSchemaResultUid(ethCallResult);
  return word1 !== null && word1 === expectedNorm;
}

/**
 * Extract the 32-byte `attestationUid` from a confirmed EAS `attest` receipt.
 * Strictly checks `log.address === EAS`, `topics[0] === Attested`, and
 * `topics[3] === schemaUid` before reading `log.data.slice(0, 66)`.
 */
export function extractAttestationUidFromLogs(
  logs: readonly EthereumLog[] | undefined,
  schemaUid: string = PITGATE_EAS_SCHEMA_UID
): string | null {
  if (!logs || logs.length === 0) {
    return null;
  }
  const targetAddress = BASE_SEPOLIA_EAS_CONTRACT.toLowerCase();
  const targetSchema = schemaUid.toLowerCase();

  for (const log of logs) {
    if (log.address.toLowerCase() !== targetAddress) {
      continue;
    }
    if (!log.topics || log.topics.length < 4) {
      continue;
    }
    if (log.topics[0].toLowerCase() !== EAS_ATTESTED_EVENT_TOPIC) {
      continue;
    }
    if (log.topics[3].toLowerCase() !== targetSchema) {
      continue;
    }
    if (
      typeof log.data === "string" &&
      log.data.startsWith("0x") &&
      log.data.length >= 66
    ) {
      const candidate = log.data.slice(0, 66).toLowerCase();
      if (BYTES32_RE.test(candidate) && candidate !== ZERO_BYTES32) {
        return candidate;
      }
    }
  }
  return null;
}

/**
 * Convert a dashboard `AuditCertificate` into a `PitGateEasPayload`.
 */
export function payloadFromAuditCertificate(
  cert: EasCertificateLike
): PitGateEasPayload {
  const certHex = normalizeBytes32Hex(
    cert.certificate_sha256,
    "certificate_sha256"
  );
  const rawDataset =
    cert.artifact_sha256 && HEX64_RE.test(cert.artifact_sha256)
      ? cert.artifact_sha256.toLowerCase()
      : certHex;
  const parsedMs = cert.issued_at_utc ? Date.parse(cert.issued_at_utc) : NaN;
  const auditedAtUnix = Number.isFinite(parsedMs)
    ? Math.floor(parsedMs / 1000)
    : Math.floor(Date.now() / 1000);
  const versionPrefix = cert.certificate_version ?? "0.1";
  const policyVersion =
    cert.policy_sha256 && cert.policy_sha256.length >= 16
      ? `v${versionPrefix}:${cert.policy_sha256.slice(0, 16).toLowerCase()}`
      : `v${versionPrefix}:canonical`;

  return {
    certificateSha256: "0x" + certHex,
    modelId: cert.model_id,
    auditStatus: cert.status === "APPROVED" ? "APPROVED" : "REJECTED",
    datasetSha256: rawDataset,
    auditedAtUnix,
    policyVersion,
  };
}
