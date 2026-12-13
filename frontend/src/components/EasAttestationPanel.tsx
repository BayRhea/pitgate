import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  ExternalLink,
  Link2,
  Loader2,
  ShieldCheck,
  Wallet,
  XCircle,
} from "lucide-react";
import {
  BASE_SEPOLIA_BASESCAN_BASE_URL,
  BASE_SEPOLIA_CHAIN_ID,
  BASE_SEPOLIA_CHAIN_ID_HEX,
  BASE_SEPOLIA_EAS_CONTRACT,
  BASE_SEPOLIA_EASSCAN_BASE_URL,
  BASE_SEPOLIA_NETWORK_NAME,
  BASE_SEPOLIA_RPC_URL,
  BASE_SEPOLIA_SCHEMA_REGISTRY,
  CONFIRMED_REAL_MARKET_4H_ATTESTATION,
  PITGATE_EAS_SCHEMA,
  PITGATE_EAS_SCHEMA_UID,
  REAL_MARKET_EXP4_PAYLOAD,
  buildAttestCalldata,
  buildGetSchemaCalldata,
  buildRegisterSchemaCalldata,
  encodePitgateAttestationData,
  extractAttestationUidFromLogs,
  isSchemaRegisteredOnChain,
  payloadFromAuditCertificate,
} from "../utils/easCalldata";
import type {
  EasCertificateLike,
  EthereumProvider,
  EthereumTransactionReceipt,
  PitGateEasPayload,
} from "../utils/easCalldata";

interface EasAttestationPanelProps {
  readonly activeCertificate: EasCertificateLike;
}

type PayloadSource = "exp4_real_market" | "dashboard_certificate";

interface WindowWithEthereum extends Window {
  ethereum?: EthereumProvider;
}

function getEthereumProvider(): EthereumProvider | null {
  if (typeof window === "undefined") {
    return null;
  }
  const win = window as WindowWithEthereum;
  return win.ethereum ?? null;
}

function getRpcErrorCode(err: unknown): number | null {
  if (typeof err === "object" && err !== null && "code" in err) {
    const code = (err as { code?: unknown }).code;
    if (typeof code === "number") {
      return code;
    }
  }
  return null;
}

function getErrorMessage(err: unknown): string {
  if (err instanceof Error && err.message) {
    return err.message;
  }
  if (typeof err === "object" && err !== null && "message" in err) {
    const msg = (err as { message?: unknown }).message;
    if (typeof msg === "string" && msg.length > 0) {
      return msg;
    }
  }
  return "Unexpected wallet or RPC error.";
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

async function waitForTransactionReceipt(
  provider: EthereumProvider,
  txHash: string,
  maxAttempts = 60,
  intervalMs = 2000
): Promise<EthereumTransactionReceipt> {
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const raw = await provider.request({
      method: "eth_getTransactionReceipt",
      params: [txHash],
    });
    if (raw && typeof raw === "object") {
      return raw as EthereumTransactionReceipt;
    }
    await sleep(intervalMs);
  }
  throw new Error(
    `Timed out waiting for transaction receipt (${txHash}). Check BaseScan and retry.`
  );
}

export function EasAttestationPanel({
  activeCertificate,
}: EasAttestationPanelProps) {
  const [payloadSource, setPayloadSource] =
    useState<PayloadSource>("exp4_real_market");
  const [account, setAccount] = useState<string | null>(null);
  const [chainIdHex, setChainIdHex] = useState<string | null>(null);
  const [isConnecting, setIsConnecting] = useState(false);

  const [schemaRegistered, setSchemaRegistered] = useState<boolean | null>(
    null
  );
  const [isCheckingSchema, setIsCheckingSchema] = useState(false);
  const [registerTxHash, setRegisterTxHash] = useState<string | null>(null);

  const [isAttesting, setIsAttesting] = useState(false);
  const [attestTxHash, setAttestTxHash] = useState<string | null>(null);
  const [attestationUid, setAttestationUid] = useState<string | null>(null);

  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [copiedJson, setCopiedJson] = useState(false);

  const isOnBaseSepolia =
    chainIdHex !== null &&
    chainIdHex.toLowerCase() === BASE_SEPOLIA_CHAIN_ID_HEX;

  const activePayload: PitGateEasPayload = useMemo(() => {
    if (payloadSource === "exp4_real_market") {
      return REAL_MARKET_EXP4_PAYLOAD;
    }
    return payloadFromAuditCertificate(activeCertificate);
  }, [payloadSource, activeCertificate]);

  const encodedData = useMemo(
    () => encodePitgateAttestationData(activePayload),
    [activePayload]
  );

  const attestationRecordJson = useMemo(() => {
    if (!attestationUid) {
      return null;
    }
    return JSON.stringify(
      {
        network: BASE_SEPOLIA_NETWORK_NAME,
        chainId: BASE_SEPOLIA_CHAIN_ID,
        easContract: BASE_SEPOLIA_EAS_CONTRACT,
        schemaRegistryContract: BASE_SEPOLIA_SCHEMA_REGISTRY,
        schemaUid: PITGATE_EAS_SCHEMA_UID,
        attestationUid,
        txHash: attestTxHash,
        certificateSha256: activePayload.certificateSha256,
        modelId: activePayload.modelId,
        auditStatus: activePayload.auditStatus,
        datasetSha256: activePayload.datasetSha256,
        auditedAtUnix: activePayload.auditedAtUnix,
        policyVersion: activePayload.policyVersion,
        easscanUrl: `${BASE_SEPOLIA_EASSCAN_BASE_URL}/attestation/view/${attestationUid}`,
        easscanSchemaUrl: `${BASE_SEPOLIA_EASSCAN_BASE_URL}/schema/view/${PITGATE_EAS_SCHEMA_UID}`,
        encodedData,
      },
      null,
      2
    );
  }, [attestationUid, attestTxHash, activePayload, encodedData]);

  useEffect(() => {
    const provider = getEthereumProvider();
    if (!provider || !provider.on || !provider.removeListener) {
      return;
    }

    const handleAccountsChanged = (...args: unknown[]) => {
      const list = args[0];
      if (Array.isArray(list) && typeof list[0] === "string") {
        setAccount(list[0]);
      } else {
        setAccount(null);
      }
    };

    const handleChainChanged = (...args: unknown[]) => {
      const nextChain = args[0];
      if (typeof nextChain === "string") {
        setChainIdHex(nextChain.toLowerCase());
      }
    };

    provider.on("accountsChanged", handleAccountsChanged);
    provider.on("chainChanged", handleChainChanged);
    return () => {
      provider.removeListener?.("accountsChanged", handleAccountsChanged);
      provider.removeListener?.("chainChanged", handleChainChanged);
    };
  }, []);

  const ensureBaseSepoliaNetwork = useCallback(
    async (provider: EthereumProvider): Promise<string> => {
      const currentChain = await provider.request({ method: "eth_chainId" });
      const normalized =
        typeof currentChain === "string" ? currentChain.toLowerCase() : "";
      setChainIdHex(normalized);

      if (normalized === BASE_SEPOLIA_CHAIN_ID_HEX) {
        return normalized;
      }

      try {
        await provider.request({
          method: "wallet_switchEthereumChain",
          params: [{ chainId: BASE_SEPOLIA_CHAIN_ID_HEX }],
        });
      } catch (switchErr: unknown) {
        if (getRpcErrorCode(switchErr) === 4902) {
          await provider.request({
            method: "wallet_addEthereumChain",
            params: [
              {
                chainId: BASE_SEPOLIA_CHAIN_ID_HEX,
                chainName: BASE_SEPOLIA_NETWORK_NAME,
                rpcUrls: [BASE_SEPOLIA_RPC_URL],
                nativeCurrency: {
                  name: "Ether",
                  symbol: "ETH",
                  decimals: 18,
                },
                blockExplorerUrls: [BASE_SEPOLIA_BASESCAN_BASE_URL],
              },
            ],
          });
        } else {
          throw switchErr;
        }
      }

      const verifiedChain = await provider.request({ method: "eth_chainId" });
      const verifiedNorm =
        typeof verifiedChain === "string" ? verifiedChain.toLowerCase() : "";
      setChainIdHex(verifiedNorm);
      if (verifiedNorm !== BASE_SEPOLIA_CHAIN_ID_HEX) {
        throw new Error(
          `Fail-closed network guard: wallet must be on Base Sepolia (${BASE_SEPOLIA_CHAIN_ID_HEX}), got ${verifiedNorm || "unknown"}.`
        );
      }
      return verifiedNorm;
    },
    []
  );

  const checkSchemaOnChain = useCallback(
    async (provider: EthereumProvider): Promise<boolean> => {
      const callData = buildGetSchemaCalldata(PITGATE_EAS_SCHEMA_UID);
      const rawResult = await provider.request({
        method: "eth_call",
        params: [
          {
            to: BASE_SEPOLIA_SCHEMA_REGISTRY,
            data: callData,
          },
          "latest",
        ],
      });
      if (typeof rawResult !== "string") {
        return false;
      }
      return isSchemaRegisteredOnChain(rawResult, PITGATE_EAS_SCHEMA_UID);
    },
    []
  );

  const handleConnectWallet = useCallback(async () => {
    setErrorMessage(null);
    const provider = getEthereumProvider();
    if (!provider) {
      setErrorMessage(
        "No EIP-1193 wallet detected (window.ethereum unavailable). Open this page in MetaMask Browser or install MetaMask."
      );
      return;
    }
    setIsConnecting(true);
    try {
      const accounts = await provider.request({
        method: "eth_requestAccounts",
      });
      if (!Array.isArray(accounts) || typeof accounts[0] !== "string") {
        throw new Error("Wallet did not return an active account.");
      }
      setAccount(accounts[0]);
      await ensureBaseSepoliaNetwork(provider);
      const alreadyRegistered = await checkSchemaOnChain(provider);
      setSchemaRegistered(alreadyRegistered);
    } catch (err: unknown) {
      setErrorMessage(getErrorMessage(err));
    } finally {
      setIsConnecting(false);
    }
  }, [ensureBaseSepoliaNetwork, checkSchemaOnChain]);

  const handleRegisterSchema = useCallback(async () => {
    setErrorMessage(null);
    const provider = getEthereumProvider();
    if (!provider || !account) {
      setErrorMessage("Connect your wallet on Base Sepolia first.");
      return;
    }

    setIsCheckingSchema(true);
    try {
      await ensureBaseSepoliaNetwork(provider);

      // Pre-check on-chain via getSchema(bytes32) Word 1
      const alreadyRegistered = await checkSchemaOnChain(provider);
      if (alreadyRegistered) {
        setSchemaRegistered(true);
        return;
      }

      const calldata = buildRegisterSchemaCalldata();
      const txResult = await provider.request({
        method: "eth_sendTransaction",
        params: [
          {
            from: account,
            to: BASE_SEPOLIA_SCHEMA_REGISTRY,
            data: calldata,
          },
        ],
      });
      if (typeof txResult !== "string" || !txResult.startsWith("0x")) {
        throw new Error("Wallet did not return a valid transaction hash.");
      }
      setRegisterTxHash(txResult);

      const receipt = await waitForTransactionReceipt(provider, txResult);
      if (receipt.status !== "0x1") {
        throw new Error(
          `Schema registration transaction reverted on-chain (status=${receipt.status ?? "unknown"}).`
        );
      }
      setSchemaRegistered(true);
    } catch (err: unknown) {
      setErrorMessage(getErrorMessage(err));
    } finally {
      setIsCheckingSchema(false);
    }
  }, [account, ensureBaseSepoliaNetwork, checkSchemaOnChain]);

  const handleAttestOnChain = useCallback(async () => {
    setErrorMessage(null);
    setAttestationUid(null);
    setCopiedJson(false);

    const provider = getEthereumProvider();
    if (!provider || !account) {
      setErrorMessage("Connect your wallet on Base Sepolia first.");
      return;
    }
    if (!schemaRegistered) {
      setErrorMessage(
        "Verify or register the PitGate schema (Step 1) before submitting an attestation."
      );
      return;
    }

    setIsAttesting(true);
    try {
      await ensureBaseSepoliaNetwork(provider);

      const calldata = buildAttestCalldata(
        activePayload,
        PITGATE_EAS_SCHEMA_UID
      );
      const txResult = await provider.request({
        method: "eth_sendTransaction",
        params: [
          {
            from: account,
            to: BASE_SEPOLIA_EAS_CONTRACT,
            data: calldata,
          },
        ],
      });
      if (typeof txResult !== "string" || !txResult.startsWith("0x")) {
        throw new Error("Wallet did not return a valid transaction hash.");
      }
      setAttestTxHash(txResult);

      const receipt = await waitForTransactionReceipt(provider, txResult);
      if (receipt.status !== "0x1") {
        throw new Error(
          `Attestation transaction reverted on-chain (status=${receipt.status ?? "unknown"}).`
        );
      }

      const uid = extractAttestationUidFromLogs(
        receipt.logs,
        PITGATE_EAS_SCHEMA_UID
      );
      if (!uid) {
        throw new Error(
          "Transaction confirmed, but no matching EAS Attested event log was found in the receipt."
        );
      }
      setAttestationUid(uid);
    } catch (err: unknown) {
      setErrorMessage(getErrorMessage(err));
    } finally {
      setIsAttesting(false);
    }
  }, [account, schemaRegistered, activePayload, ensureBaseSepoliaNetwork]);

  const handleCopyJson = useCallback(async () => {
    if (!attestationRecordJson) {
      return;
    }
    try {
      await navigator.clipboard.writeText(attestationRecordJson);
      setCopiedJson(true);
      window.setTimeout(() => setCopiedJson(false), 2500);
    } catch {
      setErrorMessage("Clipboard copy failed. Select and copy the JSON below.");
    }
  }, [attestationRecordJson]);

  return (
    <section className="space-y-6">
      {/* Confirmed On-Chain Proof Card */}
      <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/5 p-5 shadow-sm dark:border-emerald-500/30 dark:bg-emerald-950/20">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
            <h2 className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
              Confirmed On-Chain Proof (Base Sepolia EAS)
            </h2>
            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-700 dark:text-emerald-300">
              {CONFIRMED_REAL_MARKET_4H_ATTESTATION.status}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <a
              href={CONFIRMED_REAL_MARKET_4H_ATTESTATION.easscanUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-white px-2.5 py-1 font-semibold text-emerald-700 transition hover:bg-emerald-50 dark:bg-slate-900 dark:text-emerald-300 dark:hover:bg-slate-800"
            >
              EASScan Attestation
              <ExternalLink className="h-3 w-3" />
            </a>
            <a
              href={CONFIRMED_REAL_MARKET_4H_ATTESTATION.easscanSchemaUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 font-semibold text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              EASScan Schema
              <ExternalLink className="h-3 w-3" />
            </a>
            <a
              href={CONFIRMED_REAL_MARKET_4H_ATTESTATION.basescanTxUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 font-semibold text-sky-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-sky-300 dark:hover:bg-slate-800"
            >
              BaseScan Tx
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-2 rounded-xl border border-emerald-500/20 bg-white/80 p-3 font-mono text-[11px] dark:bg-slate-950/60 sm:grid-cols-3">
          <div>
            <span className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
              Model &amp; Verdict
            </span>
            <div className="mt-0.5 text-slate-800 dark:text-slate-200">
              {CONFIRMED_REAL_MARKET_4H_ATTESTATION.modelId} ·{" "}
              <span className="font-bold text-rose-600 dark:text-rose-400">
                {CONFIRMED_REAL_MARKET_4H_ATTESTATION.auditStatus}
              </span>
            </div>
          </div>
          <div>
            <span className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
              Attestation UID
            </span>
            <div className="mt-0.5 truncate text-slate-800 dark:text-slate-200">
              {CONFIRMED_REAL_MARKET_4H_ATTESTATION.attestationUid}
            </div>
          </div>
          <div>
            <span className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
              Transaction Hash
            </span>
            <div className="mt-0.5 truncate text-slate-800 dark:text-slate-200">
              {CONFIRMED_REAL_MARKET_4H_ATTESTATION.txHash}
            </div>
          </div>
        </div>

        <div className="mt-2.5 rounded-lg border border-amber-500/25 bg-amber-500/5 px-3 py-2 text-[11px] text-slate-700 dark:text-slate-300">
          <span className="font-semibold text-amber-800 dark:text-amber-300">
            Trust Boundary (Schema #{CONFIRMED_REAL_MARKET_4H_ATTESTATION.schemaIndex}):
          </span>{" "}
          {CONFIRMED_REAL_MARKET_4H_ATTESTATION.schemaCreatorNote}{" "}
          {CONFIRMED_REAL_MARKET_4H_ATTESTATION.trustBoundaryNote}
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900/80">
        {/* Header */}
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <Link2 className="h-5 w-5 text-emerald-600 dark:text-emerald-400" />
              <h2 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">
                Base Sepolia EAS On-Chain Attestation (2-Click MetaMask)
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Pure EIP-1193 (<code className="font-mono">window.ethereum</code>)
              signing with zero Web3 libraries and zero private keys. Strictly
              locked to{" "}
              <strong className="text-slate-700 dark:text-slate-200">
                Base Sepolia (chainId 84532 / 0x14a34)
              </strong>
              .
            </p>
          </div>

          <button
            type="button"
            disabled={isConnecting}
            onClick={() => void handleConnectWallet()}
            className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold shadow-sm transition ${
              account && isOnBaseSepolia
                ? "bg-emerald-600 text-white hover:bg-emerald-500"
                : "bg-sky-600 text-white hover:bg-sky-500"
            }`}
          >
            {isConnecting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Wallet className="h-3.5 w-3.5" />
            )}
            {account && isOnBaseSepolia
              ? `${account.slice(0, 6)}...${account.slice(-4)} · Base Sepolia`
              : "Connect Wallet & Switch to Base Sepolia"}
          </button>
        </div>

        {/* Network / Wallet Status Strip */}
        <div className="mt-4 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-950/60">
          <span className="font-mono text-slate-600 dark:text-slate-300">
            Wallet: {account ?? "Not connected"}
          </span>
          <span className="text-slate-300 dark:text-slate-700">|</span>
          <span
            className={`font-mono font-semibold ${
              isOnBaseSepolia
                ? "text-emerald-600 dark:text-emerald-400"
                : "text-amber-600 dark:text-amber-400"
            }`}
          >
            Network:{" "}
            {chainIdHex === null
              ? "Unknown"
              : isOnBaseSepolia
                ? "Base Sepolia (0x14a34)"
                : `Wrong Network (${chainIdHex}) — Blocked`}
          </span>
          <span className="text-slate-300 dark:text-slate-700">|</span>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
            SchemaUID: {PITGATE_EAS_SCHEMA_UID.slice(0, 14)}...
            {PITGATE_EAS_SCHEMA_UID.slice(-8)}
          </span>
        </div>

        {/* Payload Source Selector */}
        <div className="mt-5">
          <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
            Attestation Payload Source
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => {
                setPayloadSource("exp4_real_market");
                setAttestationUid(null);
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                payloadSource === "exp4_real_market"
                  ? "bg-emerald-600 text-white shadow-sm"
                  : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              }`}
            >
              Real 4h Hyperliquid Audit (exp4_honest_causal · REJECTED)
            </button>
            <button
              type="button"
              onClick={() => {
                setPayloadSource("dashboard_certificate");
                setAttestationUid(null);
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                payloadSource === "dashboard_certificate"
                  ? "bg-emerald-600 text-white shadow-sm"
                  : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              }`}
            >
              Active Dashboard Certificate ({activeCertificate.model_id} ·{" "}
              {activeCertificate.status})
            </button>
          </div>
        </div>

        {/* Deterministic Schema & 6-Field Preview */}
        <div className="mt-4 grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 font-mono text-xs dark:border-slate-800 dark:bg-slate-950/70 sm:grid-cols-2">
          <div className="sm:col-span-2">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Canonical Schema String &amp; Deterministic SchemaUID
            </div>
            <div className="mt-1 break-all text-slate-800 dark:text-slate-200">
              {PITGATE_EAS_SCHEMA}
            </div>
            <div className="mt-1 break-all text-emerald-700 dark:text-emerald-400">
              schemaUid = {PITGATE_EAS_SCHEMA_UID}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
              certificateSha256 (bytes32)
            </div>
            <div className="mt-0.5 break-all text-slate-800 dark:text-slate-200">
              {activePayload.certificateSha256}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
              datasetSha256 (string)
            </div>
            <div className="mt-0.5 break-all text-slate-800 dark:text-slate-200">
              {activePayload.datasetSha256}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
              modelId &amp; auditStatus
            </div>
            <div className="mt-0.5 text-slate-800 dark:text-slate-200">
              {activePayload.modelId} ·{" "}
              <span
                className={
                  activePayload.auditStatus === "APPROVED"
                    ? "font-bold text-emerald-600 dark:text-emerald-400"
                    : "font-bold text-rose-600 dark:text-rose-400"
                }
              >
                {activePayload.auditStatus}
              </span>
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
              auditedAtUnix &amp; policyVersion
            </div>
            <div className="mt-0.5 text-slate-800 dark:text-slate-200">
              {activePayload.auditedAtUnix} · {activePayload.policyVersion}
            </div>
          </div>
        </div>

        {/* 2-Click Action Buttons */}
        <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {/* Step 1: Register Schema */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-900 dark:text-white">
                Step 1 — Register Schema
              </span>
              {schemaRegistered === true && (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" />
                  Already Registered
                </span>
              )}
            </div>
            <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
              Checks <code className="font-mono">getSchema(schemaUid)</code> on{" "}
              <code className="font-mono">0x4200...0020</code> first. Skips
              transaction if already registered.
            </p>
            <button
              type="button"
              disabled={!account || !isOnBaseSepolia || isCheckingSchema}
              onClick={() => void handleRegisterSchema()}
              className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-slate-100 dark:text-slate-900 dark:hover:bg-white"
            >
              {isCheckingSchema ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <ShieldCheck className="h-3.5 w-3.5" />
              )}
              {schemaRegistered === true
                ? "Schema Ready (Re-Verify)"
                : isCheckingSchema
                  ? "Checking / Registering..."
                  : "1. Verify or Register Schema"}
            </button>
            {registerTxHash && (
              <a
                href={`${BASE_SEPOLIA_BASESCAN_BASE_URL}/tx/${registerTxHash}`}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-2 inline-flex items-center gap-1 font-mono text-[11px] text-sky-600 hover:underline dark:text-sky-400"
              >
                Register Tx: {registerTxHash.slice(0, 14)}...
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>

          {/* Step 2: Attest On-Chain */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-900 dark:text-white">
                Step 2 — Attest On-Chain
              </span>
              {attestationUid && (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" />
                  Attested
                </span>
              )}
            </div>
            <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
              Submits <code className="font-mono">attest(...)</code> to EAS{" "}
              <code className="font-mono">0x4200...0021</code> and parses the
              verified <code className="font-mono">Attested</code> event UID.
            </p>
            <button
              type="button"
              disabled={
                !account ||
                !isOnBaseSepolia ||
                schemaRegistered !== true ||
                isAttesting
              }
              onClick={() => void handleAttestOnChain()}
              className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isAttesting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Link2 className="h-3.5 w-3.5" />
              )}
              {isAttesting
                ? "Awaiting Confirmation..."
                : "2. Attest On-Chain (Base Sepolia)"}
            </button>
            {attestTxHash && (
              <a
                href={`${BASE_SEPOLIA_BASESCAN_BASE_URL}/tx/${attestTxHash}`}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-2 inline-flex items-center gap-1 font-mono text-[11px] text-sky-600 hover:underline dark:text-sky-400"
              >
                Attest Tx: {attestTxHash.slice(0, 14)}...
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        </div>

        {/* Fail-Closed Error Banner */}
        {errorMessage && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-900 dark:text-rose-200"
          >
            <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" />
            <div>
              <div className="font-bold">Attestation Guard / Wallet Error</div>
              <p className="mt-0.5 font-mono text-[11px] opacity-90">
                {errorMessage}
              </p>
            </div>
          </div>
        )}

        {/* Wrong-Network Warning */}
        {account && !isOnBaseSepolia && !errorMessage && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-900 dark:text-amber-200"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
            <div>
              <div className="font-bold">
                Fail-Closed Network Lock: Switch to Base Sepolia (0x14a34)
              </div>
              <p className="mt-0.5 text-[11px] opacity-90">
                Transactions on Ethereum Mainnet or other chains are strictly
                blocked. Click &ldquo;Connect Wallet &amp; Switch to Base
                Sepolia&rdquo; above.
              </p>
            </div>
          </div>
        )}

        {/* Confirmed Attestation Result & EASScan Links */}
        {attestationUid && attestationRecordJson && (
          <div className="mt-5 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4 text-xs text-emerald-950 dark:text-emerald-100">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-bold">
                <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
                On-Chain Base Sepolia EAS Attestation Confirmed
              </div>
              <button
                type="button"
                onClick={() => void handleCopyJson()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-emerald-500"
              >
                <Copy className="h-3 w-3" />
                {copiedJson ? "Copied JSON!" : "Copy Attestation JSON"}
              </button>
            </div>

            <div className="mt-3 flex flex-wrap gap-3 font-mono text-[11px]">
              <a
                href={`${BASE_SEPOLIA_EASSCAN_BASE_URL}/schema/view/${PITGATE_EAS_SCHEMA_UID}`}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded-md bg-white/80 px-2.5 py-1 text-emerald-800 hover:underline dark:bg-slate-900/80 dark:text-emerald-300"
              >
                View Schema on EASScan
                <ExternalLink className="h-3 w-3" />
              </a>
              <a
                href={`${BASE_SEPOLIA_EASSCAN_BASE_URL}/attestation/view/${attestationUid}`}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded-md bg-white/80 px-2.5 py-1 text-emerald-800 hover:underline dark:bg-slate-900/80 dark:text-emerald-300"
              >
                View Attestation on EASScan
                <ExternalLink className="h-3 w-3" />
              </a>
            </div>

            <pre className="mt-3 max-h-60 overflow-auto rounded-lg border border-emerald-500/20 bg-white/80 p-3 font-mono text-[11px] text-slate-800 dark:bg-slate-950/80 dark:text-slate-200">
              {attestationRecordJson}
            </pre>
          </div>
        )}
      </div>
    </section>
  );
}
