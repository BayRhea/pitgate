import { useCallback, useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileJson,
  ShieldAlert,
  ShieldCheck,
  Upload,
  XCircle,
} from "lucide-react";
import { APPROVED_CERTIFICATE_RAW_JSON } from "../data/sampleDataset";
import { verifyCertificateJsonOffline } from "../utils/canonicalSha256";
import type { CertificateVerificationResult } from "../utils/canonicalSha256";

function buildTamperedSampleJson(validRawJson: string): string {
  // Alter a single digit in `pbo` (0.067 -> 0.068) while preserving the original signature.
  if (validRawJson.includes('"pbo": 0.067')) {
    return validRawJson.replace('"pbo": 0.067', '"pbo": 0.068');
  }
  return validRawJson.replace('"holdout_auc": 0.777', '"holdout_auc": 0.778');
}

export function CertificateVerifier() {
  const [rawJson, setRawJson] = useState<string>(APPROVED_CERTIFICATE_RAW_JSON);
  const [sourceLabel, setSourceLabel] = useState<string>(
    "Embedded Valid Sample (planted_edge_sandbox_lgbm_v0.1)"
  );
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isVerifying, setIsVerifying] = useState<boolean>(false);
  const [result, setResult] = useState<CertificateVerificationResult | null>(
    null
  );
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const runVerification = useCallback(async (inputJson: string) => {
    setIsVerifying(true);
    try {
      const outcome = await verifyCertificateJsonOffline(inputJson);
      setResult(outcome);
    } finally {
      setIsVerifying(false);
    }
  }, []);

  useEffect(() => {
    void runVerification(rawJson);
  }, [rawJson, runVerification]);

  const handleLoadValidSample = useCallback(() => {
    setSourceLabel("Embedded Valid Sample (planted_edge_sandbox_lgbm_v0.1)");
    setRawJson(APPROVED_CERTIFICATE_RAW_JSON);
  }, []);

  const handleSimulateTampered = useCallback(() => {
    setSourceLabel("Simulated Tampered Certificate (pbo: 0.067 -> 0.068)");
    setRawJson(buildTamperedSampleJson(APPROVED_CERTIFICATE_RAW_JSON));
  }, []);

  const handleFileObject = useCallback((file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === "string" ? reader.result : "";
      setSourceLabel(`Local File: ${file.name}`);
      setRawJson(text);
    };
    reader.readAsText(file);
  }, []);

  const handleFileChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      if (file) {
        handleFileObject(file);
      }
      event.target.value = "";
    },
    [handleFileObject]
  );

  const handleDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setIsDragging(false);
      const file = event.dataTransfer.files?.[0];
      if (file) {
        handleFileObject(file);
      }
    },
    [handleFileObject]
  );

  const handleTextareaChange = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) => {
      setSourceLabel("Pasted JSON");
      setRawJson(event.target.value);
    },
    []
  );

  const isVerified = result?.status === "VERIFIED";
  const isTampered = result?.status === "TAMPERED";
  const isUnsupported = result?.status === "UNSUPPORTED";

  return (
    <section className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900/80">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <FileJson className="h-5 w-5 text-emerald-600 dark:text-emerald-400" />
              <h2 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">
                Zero-Server WebCrypto SHA-256 Certificate Verifier
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Verifies any PitGate{" "}
              <code className="font-mono text-[11px]">
                audit_certificate.json
              </code>{" "}
              100% locally in your browser using{" "}
              <code className="font-mono text-[11px]">
                window.crypto.subtle.digest(&quot;SHA-256&quot;)
              </code>{" "}
              with raw numeric lexeme preservation (exact Python canonical JSON
              parity).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleLoadValidSample}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-500"
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Load Valid Sample Certificate
            </button>
            <button
              type="button"
              onClick={handleSimulateTampered}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-rose-500"
            >
              <ShieldAlert className="h-3.5 w-3.5" />
              Simulate Tampered Certificate
            </button>
          </div>
        </div>

        {/* Verification Verdict Banner */}
        <div className="mt-5">
          {isUnsupported && (
            <div
              role="alert"
              className="flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-amber-900 dark:text-amber-200"
            >
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-500" />
              <div>
                <div className="text-sm font-bold">
                  WEBCRYPTO UNAVAILABLE (INSECURE CONTEXT)
                </div>
                <p className="mt-1 text-xs opacity-90">{result?.error}</p>
              </div>
            </div>
          )}

          {isVerified && (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4 text-emerald-900 dark:text-emerald-200"
            >
              <div className="flex items-start gap-3">
                <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-500" />
                <div>
                  <div className="text-sm font-bold tracking-wide">
                    VERIFIED — CANONICAL SHA-256 SIGNATURE MATCHES
                  </div>
                  <p className="mt-0.5 text-xs opacity-90">
                    Model:{" "}
                    <span className="font-mono font-semibold">
                      {result.modelId ?? "unknown"}
                    </span>{" "}
                    · Firewall Status:{" "}
                    <span className="font-mono font-semibold">
                      {result.certificateStatus ?? "unknown"}
                    </span>{" "}
                    · Issued:{" "}
                    <span className="font-mono">
                      {result.issuedAtUtc ?? "n/a"}
                    </span>
                  </p>
                </div>
              </div>
              <span className="rounded-full bg-emerald-600 px-3 py-1 font-mono text-[11px] font-bold text-white">
                VERIFIED
              </span>
            </div>
          )}

          {isTampered && (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/50 bg-rose-500/10 p-4 text-rose-900 dark:text-rose-200"
            >
              <div className="flex items-start gap-3">
                <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-500" />
                <div>
                  <div className="text-sm font-bold tracking-wide">
                    TAMPERED / HASH MISMATCH
                  </div>
                  <p className="mt-0.5 text-xs opacity-90">{result.error}</p>
                </div>
              </div>
              <span className="rounded-full bg-rose-600 px-3 py-1 font-mono text-[11px] font-bold text-white">
                TAMPERED / HASH MISMATCH
              </span>
            </div>
          )}

          {result?.status === "INVALID" && (
            <div
              role="alert"
              className="flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-amber-900 dark:text-amber-200"
            >
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-500" />
              <div>
                <div className="text-sm font-bold">INVALID CERTIFICATE JSON</div>
                <p className="mt-0.5 font-mono text-xs opacity-90">
                  {result.error}
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Digest Comparison Table */}
        {(result?.declaredSha256 || result?.computedSha256) && (
          <div className="mt-4 grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 font-mono text-xs dark:border-slate-800 dark:bg-slate-950/70">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Declared certificate_sha256
              </div>
              <div className="mt-1 break-all text-slate-800 dark:text-slate-200">
                {result.declaredSha256 ?? "—"}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Computed WebCrypto SHA-256 (Canonical Unsigned Payload)
              </div>
              <div
                className={`mt-1 break-all font-semibold ${
                  isVerified
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-rose-600 dark:text-rose-400"
                }`}
              >
                {isVerifying ? "Computing..." : (result.computedSha256 ?? "—")}
              </div>
            </div>
          </div>
        )}

        {/* Drag-and-Drop & File Picker */}
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`mt-5 flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-6 text-center transition ${
            isDragging
              ? "border-emerald-500 bg-emerald-500/10"
              : "border-slate-300 bg-slate-50/70 dark:border-slate-700 dark:bg-slate-950/40"
          }`}
        >
          <Upload className="h-6 w-6 text-slate-400" />
          <p className="mt-2 text-xs font-medium text-slate-700 dark:text-slate-200">
            Drag &amp; drop <code className="font-mono">audit_certificate.json</code>{" "}
            here, or select a file locally
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
            Zero network requests — your certificate never leaves the browser.
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="mt-3 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            Choose audit_certificate.json
          </button>
        </div>

        {/* Raw JSON Paste Editor */}
        <div className="mt-5">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <label
              htmlFor="certificate-json-input"
              className="font-semibold text-slate-700 dark:text-slate-200"
            >
              Raw Certificate JSON
            </label>
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Source: {sourceLabel}
            </span>
          </div>
          <textarea
            id="certificate-json-input"
            value={rawJson}
            onChange={handleTextareaChange}
            rows={14}
            spellCheck={false}
            className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800 outline-none focus:border-emerald-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          />
        </div>
      </div>
    </section>
  );
}
