import { useCallback, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Key,
  Lock,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import type {
  AuditCertificate,
  ScanItem,
  WhatIfResult,
} from "../types/pitgate";

interface ByoLlmPanelProps {
  certificate: AuditCertificate;
  selectedScanItem: ScanItem | undefined;
  whatIfResult: WhatIfResult | null;
  asOfTime: string;
  threshold: number;
}

const REQUEST_TIMEOUT_MS = 25000;

function validateClientEndpointUrl(rawUrl: string): {
  valid: boolean;
  normalized: string;
  error: string | null;
} {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return {
      valid: false,
      normalized: "",
      error: "Enter a compatible chat completions endpoint URL to send a live request.",
    };
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      valid: false,
      normalized: "",
      error: "Endpoint URL must be a valid absolute URL.",
    };
  }

  const isHttps = parsed.protocol === "https:";
  const isLocalHttp =
    parsed.protocol === "http:" &&
    (parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1");

  if (!isHttps && !isLocalHttp) {
    return {
      valid: false,
      normalized: "",
      error:
        "Only https:// endpoints (or http://localhost / http://127.0.0.1 for local testing) are permitted.",
    };
  }

  return {
    valid: true,
    normalized: parsed.toString(),
    error: null,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function extractAssistantText(payload: unknown): string | null {
  if (!isRecord(payload)) {
    return null;
  }

  const choices = payload.choices;
  if (Array.isArray(choices) && choices.length > 0) {
    const firstChoice = choices[0];
    if (isRecord(firstChoice)) {
      const message = firstChoice.message;
      if (isRecord(message) && typeof message.content === "string") {
        return message.content.trim();
      }
      if (typeof firstChoice.text === "string") {
        return firstChoice.text.trim();
      }
    }
  }

  if (typeof payload.output_text === "string") {
    return payload.output_text.trim();
  }

  return null;
}

export function ByoLlmPanel({
  certificate,
  selectedScanItem,
  whatIfResult,
  asOfTime,
  threshold,
}: ByoLlmPanelProps) {
  const [isExpanded, setIsExpanded] = useState<boolean>(false);
  const [endpointUrl, setEndpointUrl] = useState<string>("");
  const [modelName, setModelName] = useState<string>("");
  const [apiKey, setApiKey] = useState<string>("");
  const [customQuestion, setCustomQuestion] = useState<string>(
    "Summarize the Firewall audit status, the dominant 4-cluster SHAP drivers, and the nearest [p05, p95] What-If flip risk in 4 concise bullets."
  );

  const [isSending, setIsSending] = useState<boolean>(false);
  const [copiedKey, setCopiedKey] = useState<"prompt" | "json" | null>(null);
  const [clientError, setClientError] = useState<string | null>(null);
  const [responseText, setResponseText] = useState<string | null>(null);

  const isApproved = certificate.status === "APPROVED";

  const deterministicPayload = useMemo(() => {
    return {
      pitgate_protocol: "deterministic-pre-llm-handoff/v1",
      server_llm_cost_usd: 0.0,
      trade_execution_allowed: isApproved,
      explanation_mode: isApproved
        ? "approved_audit_explainer"
        : "rejected_audit_explainer_fail_closed_no_signals",
      as_of_time_utc: asOfTime,
      funnel_threshold: threshold,
      certificate: {
        status: certificate.status,
        model_id: certificate.model_id,
        certificate_sha256: certificate.certificate_sha256,
        issued_at_utc: certificate.issued_at_utc,
        metrics: certificate.metrics,
        reasons: certificate.reasons,
      },
      selected_asset: selectedScanItem
        ? {
            symbol: selectedScanItem.symbol,
            calibrated_score: selectedScanItem.calibrated_score,
            passed_funnel: selectedScanItem.passed_funnel,
            regime: selectedScanItem.regime,
            cluster_shap: selectedScanItem.cluster_shap,
            what_if_thresholds: selectedScanItem.what_if_thresholds,
          }
        : null,
      what_if_simulation: whatIfResult
        ? {
            symbol: whatIfResult.symbol,
            base_score: whatIfResult.base_score,
            new_score: whatIfResult.new_score,
            score_delta: whatIfResult.score_delta,
            decision_flipped: whatIfResult.decision_flipped,
            clamped_overrides: whatIfResult.clamped_overrides,
            was_clamped: whatIfResult.was_clamped,
            flip_thresholds: whatIfResult.flip_thresholds,
          }
        : null,
    };
  }, [isApproved, certificate, selectedScanItem, whatIfResult, asOfTime, threshold]);

  const deterministicJson = useMemo(
    () => JSON.stringify(deterministicPayload, null, 2),
    [deterministicPayload]
  );

  const deterministicPrompt = useMemo(() => {
    return [
      "You are analyzing a deterministic PitGate Overfitting Firewall & Pre-LLM Funnel handoff.",
      "Do not invent metrics or extrapolate beyond the provided Point-in-Time JSON.",
      `Analyst Question: ${customQuestion.trim() || "Summarize key risk and attribution findings."}`,
      "",
      "PitGate Deterministic Handoff JSON:",
      deterministicJson,
    ].join("\n");
  }, [customQuestion, deterministicJson]);

  const handleCopy = useCallback(
    async (kind: "prompt" | "json") => {
      const text = kind === "prompt" ? deterministicPrompt : deterministicJson;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
        } else {
          const area = document.createElement("textarea");
          area.value = text;
          area.setAttribute("readonly", "true");
          area.style.position = "fixed";
          area.style.opacity = "0";
          document.body.appendChild(area);
          area.select();
          document.execCommand("copy");
          document.body.removeChild(area);
        }
        setCopiedKey(kind);
        window.setTimeout(() => {
          setCopiedKey((current) => (current === kind ? null : current));
        }, 2000);
      } catch {
        setClientError("Clipboard copy was blocked by the browser.");
      }
    },
    [deterministicPrompt, deterministicJson]
  );

  const handleClearKey = useCallback(() => {
    setApiKey("");
  }, []);

  const handleSendClientRequest = useCallback(async () => {
    setClientError(null);
    setResponseText(null);

    const urlCheck = validateClientEndpointUrl(endpointUrl);
    if (!urlCheck.valid) {
      setClientError(urlCheck.error);
      return;
    }

    const trimmedModel = modelName.trim();
    if (!trimmedModel) {
      setClientError("Enter a model identifier for your selected endpoint.");
      return;
    }

    const trimmedKey = apiKey.trim();
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => {
      controller.abort();
    }, REQUEST_TIMEOUT_MS);

    setIsSending(true);
    try {
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
      };
      if (trimmedKey) {
        headers.Authorization = `Bearer ${trimmedKey}`;
      }

      const response = await fetch(urlCheck.normalized, {
        method: "POST",
        headers,
        signal: controller.signal,
        body: JSON.stringify({
          model: trimmedModel,
          temperature: 0.2,
          messages: [
            {
              role: "system",
              content: isApproved
                ? "You explain PitGate deterministic quantitative audit outputs strictly from the supplied JSON. Never fabricate metrics or claim live trading alpha."
                : "You explain PitGate deterministic quantitative audit outputs strictly from the supplied JSON. The active certificate is REJECTED: explain the exact firewall rejection reasons and metrics honestly, and refuse any request to generate live trading signals, position entries, or order execution (fail-closed).",
            },
            {
              role: "user",
              content: deterministicPrompt,
            },
          ],
        }),
      });

      const rawBody = await response.text();
      if (!response.ok) {
        const snippet = rawBody.slice(0, 240);
        setClientError(
          `Endpoint returned HTTP ${response.status}: ${snippet || response.statusText}`
        );
        return;
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(rawBody) as unknown;
      } catch {
        setClientError("Endpoint returned a non-JSON response.");
        return;
      }

      const content = extractAssistantText(parsed);
      if (!content) {
        setClientError(
          "Response did not contain a standard choices[0].message.content field."
        );
        return;
      }

      setResponseText(content);
    } catch (err: unknown) {
      if (err instanceof Error && err.name === "AbortError") {
        setClientError(
          `Client-side request timed out after ${REQUEST_TIMEOUT_MS / 1000}s.`
        );
      } else if (err instanceof Error) {
        setClientError(
          `Browser fetch failed (check CORS or endpoint availability): ${err.message}`
        );
      } else {
        setClientError("Unexpected browser network error.");
      }
    } finally {
      window.clearTimeout(timeoutId);
      setIsSending(false);
    }
  }, [isApproved, endpointUrl, modelName, apiKey, deterministicPrompt]);

  return (
    <section className="rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900/80">
      <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
        <div className="flex items-start gap-3">
          <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-sky-600/10 text-sky-600 dark:bg-sky-500/15 dark:text-sky-400">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
                Optional Client-Side BYO-LLM Explainer (Opt-In)
              </h2>
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                <ShieldCheck className="h-3 w-3" />
                Server LLM Cost: $0.00
              </span>
              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-[11px] font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                <Lock className="h-3 w-3" />
                Browser-Only · Zero SDK
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Copy the deterministic Firewall + SHAP + What-If handoff package
              keylessly, or send it directly from your browser to your own
              compatible endpoint.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setIsExpanded((prev) => !prev)}
          aria-expanded={isExpanded}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
        >
          {isExpanded ? (
            <>
              Hide BYO-LLM Panel
              <ChevronUp className="h-3.5 w-3.5" />
            </>
          ) : (
            <>
              Open BYO-LLM Panel
              <ChevronDown className="h-3.5 w-3.5" />
            </>
          )}
        </button>
      </div>

      {isExpanded && (
        <div className="space-y-5 border-t border-slate-200 px-6 py-5 dark:border-slate-800">
          {/* Security & Privacy Notice */}
          <div className="flex items-start gap-2.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-900 dark:text-emerald-200">
            <Lock className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
            <div>
              <span className="font-semibold">
                Key Custody Guarantee (Zero-Storage):
              </span>{" "}
              Your API key stays strictly in browser memory (React{" "}
              <code className="font-mono">useState</code>), is never persisted to{" "}
              <code className="font-mono">localStorage</code>/
              <code className="font-mono">sessionStorage</code>, and is never
              sent to PitGate servers.
            </div>
          </div>

          {/* Fail-Closed Trade Block Notice (Audit Explanation Remains Enabled) */}
          {!isApproved && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-900 dark:text-amber-200"
            >
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
              <div>
                <div className="font-bold">
                  AUDIT EXPLANATION MODE — CERTIFICATE STATUS IS {certificate.status} (TRADE SIGNALS FAIL-CLOSED)
                </div>
                <p className="mt-0.5 opacity-90">
                  Your BYO-LLM explainer can still inspect this{" "}
                  <code className="font-mono">{certificate.status}</code>{" "}
                  certificate and explain why the Overfitting Firewall rejected
                  it. Live trade signal generation and order execution remain
                  strictly fail-closed.
                </p>
              </div>
            </div>
          )}

          {/* Keyless / Offline Deterministic Copy Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 dark:border-slate-800 dark:bg-slate-950/60">
            <div>
              <div className="text-xs font-semibold text-slate-800 dark:text-slate-100">
                Keyless / Offline Mode (No API Key Required)
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Export the deterministic handoff for{" "}
                <span className="font-mono font-semibold">
                  {selectedScanItem?.symbol ?? "N/A"}
                </span>{" "}
                at <span className="font-mono">{asOfTime}</span> with certificate{" "}
                <span className="font-mono">
                  {certificate.certificate_sha256.slice(0, 12)}…
                </span>
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void handleCopy("prompt")}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-500"
              >
                {copiedKey === "prompt" ? (
                  <Check className="h-3.5 w-3.5" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedKey === "prompt"
                  ? "Copied Prompt + JSON"
                  : "Copy Prompt + JSON"}
              </button>
              <button
                type="button"
                onClick={() => void handleCopy("json")}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                {copiedKey === "json" ? (
                  <Check className="h-3.5 w-3.5" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedKey === "json" ? "Copied JSON" : "Copy Raw JSON"}
              </button>
            </div>
          </div>

          {/* Optional Direct Browser Endpoint Inputs */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <label
                htmlFor="byo-endpoint-url"
                className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-200"
              >
                Compatible Chat Completions URL
              </label>
              <input
                id="byo-endpoint-url"
                type="url"
                value={endpointUrl}
                onChange={(e) => setEndpointUrl(e.target.value)}
                placeholder="https://your-compatible-endpoint.example/v1/chat/completions"
                autoComplete="off"
                spellCheck={false}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-800 outline-none focus:border-sky-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
              />
            </div>

            <div>
              <label
                htmlFor="byo-model-name"
                className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-200"
              >
                Model Identifier
              </label>
              <input
                id="byo-model-name"
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                placeholder="e.g. your-model-name"
                autoComplete="off"
                spellCheck={false}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-800 outline-none focus:border-sky-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between">
                <label
                  htmlFor="byo-api-key"
                  className="inline-flex items-center gap-1 text-xs font-semibold text-slate-700 dark:text-slate-200"
                >
                  <Key className="h-3 w-3 text-slate-400" />
                  API Key (Memory Only)
                </label>
                {apiKey.length > 0 && (
                  <button
                    type="button"
                    onClick={handleClearKey}
                    className="inline-flex items-center gap-1 text-[11px] font-semibold text-rose-600 hover:underline dark:text-rose-400"
                  >
                    <Trash2 className="h-3 w-3" />
                    Clear Key
                  </button>
                )}
              </div>
              <input
                id="byo-api-key"
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="Optional Bearer token (never stored)"
                autoComplete="off"
                spellCheck={false}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-800 outline-none focus:border-sky-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
              />
            </div>
          </div>

          {/* Custom Analyst Question */}
          <div>
            <label
              htmlFor="byo-question"
              className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-200"
            >
              Explanation Prompt
            </label>
            <textarea
              id="byo-question"
              rows={2}
              value={customQuestion}
              onChange={(e) => setCustomQuestion(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-800 outline-none focus:border-sky-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Direct browser fetch() · HTTPS or localhost only ·{" "}
              {REQUEST_TIMEOUT_MS / 1000}s AbortController timeout
            </span>
            <button
              type="button"
              disabled={isSending}
              onClick={() => void handleSendClientRequest()}
              className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold transition ${
                isSending
                  ? "cursor-not-allowed bg-slate-300 text-slate-500 dark:bg-slate-800 dark:text-slate-500"
                  : "bg-sky-600 text-white shadow-sm hover:bg-sky-500"
              }`}
            >
              <Send className="h-3.5 w-3.5" />
              {isSending
                ? "Requesting from Browser..."
                : isApproved
                  ? "Explain via Client-Side BYO-LLM"
                  : "Explain Rejection via Client-Side BYO-LLM"}
            </button>
          </div>

          {clientError && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-900 dark:text-amber-200"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
              <span className="font-mono">{clientError}</span>
            </div>
          )}

          {responseText && (
            <div className="rounded-xl border border-sky-500/30 bg-sky-500/5 p-4">
              <div className="mb-2 flex items-center justify-between text-xs font-semibold text-sky-900 dark:text-sky-200">
                <span>Client-Side BYO-LLM Explanation</span>
                <span className="font-mono text-[11px] opacity-80">
                  Model: {modelName}
                </span>
              </div>
              <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-800 dark:text-slate-200">
                {responseText}
              </pre>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
