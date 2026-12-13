import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Database,
  ExternalLink,
  FileCheck2,
  LayoutDashboard,
  Link2,
  Moon,
  Radio,
  Shield,
  Sun,
} from "lucide-react";
import {
  PitGateApiError,
  fetchCertificate,
  postScan,
  postWhatIf,
} from "./api/client";
import { ByoLlmPanel } from "./components/ByoLlmPanel";
import { CertificatePanel } from "./components/CertificatePanel";
import { CertificateVerifier } from "./components/CertificateVerifier";
import { ClusterShapChart } from "./components/ClusterShapChart";
import { EasAttestationPanel } from "./components/EasAttestationPanel";
import { FunnelTable } from "./components/FunnelTable";
import { WhatIfSimulator } from "./components/WhatIfSimulator";
import {
  APPROVED_CERTIFICATE,
  DEFAULT_SYMBOLS,
  RED_TEAM_SCENARIOS,
  SAMPLE_AS_OF_TIME,
  WHAT_IF_FEATURES,
  buildOfflineScanResponse,
  getBaselineFeatures,
  runOfflineWhatIf,
} from "./data/sampleDataset";
import { CONFIRMED_REAL_MARKET_4H_ATTESTATION } from "./utils/easCalldata";
import type {
  AuditCertificate,
  OperatingMode,
  ScanResponse,
  WhatIfResult,
} from "./types/pitgate";

type ActiveTab = "dashboard" | "verifier" | "eas";

interface PitGateWindowBridge {
  getAuditCertificate: () => {
    mode: OperatingMode;
    as_of_time: string;
    threshold: number;
    certificate: AuditCertificate;
    eas_attestation: typeof CONFIRMED_REAL_MARKET_4H_ATTESTATION;
  };
  runFunnelScan: (args?: { threshold?: number; symbol?: string }) => {
    mode: OperatingMode;
    as_of_time: string;
    threshold: number;
    selected_symbol: string;
    scan: ScanResponse;
  };
  runWhatIfScenario: (args?: {
    symbol?: string;
    overrides?: Record<string, number>;
  }) => {
    mode: OperatingMode;
    as_of_time: string;
    symbol: string;
    threshold: number;
    result: WhatIfResult;
  };
}

interface PitGateWindow extends Window {
  __PITGATE_BRIDGE__?: PitGateWindowBridge;
}

export default function App() {
  const [darkMode, setDarkMode] = useState(true);
  const [activeTab, setActiveTab] = useState<ActiveTab>("dashboard");
  const [mode, setMode] = useState<OperatingMode>("offline");
  const [apiBaseUrl, setApiBaseUrl] = useState(
    "https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run"
  );
  const [asOfTime, setAsOfTime] = useState(SAMPLE_AS_OF_TIME);
  const [threshold, setThreshold] = useState(0.65);

  const [activeScenarioId, setActiveScenarioId] = useState(
    "planted_edge_sandbox"
  );
  const [liveCertificate, setLiveCertificate] =
    useState<AuditCertificate | null>(null);
  const [liveScan, setLiveScan] = useState<ScanResponse | null>(null);
  const [liveWhatIf, setLiveWhatIf] = useState<WhatIfResult | null>(null);

  const [selectedSymbol, setSelectedSymbol] = useState<string>(
    DEFAULT_SYMBOLS[0]
  );
  const [overrideValues, setOverrideValues] = useState<Record<string, number>>(
    () => getBaselineFeatures(DEFAULT_SYMBOLS[0])
  );
  const [hasEditedOverrides, setHasEditedOverrides] = useState(false);

  const [isLoadingLive, setIsLoadingLive] = useState(false);
  const [isSubmittingWhatIf, setIsSubmittingWhatIf] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [darkMode]);

  const offlineScan = useMemo(
    () => buildOfflineScanResponse(asOfTime, threshold),
    [asOfTime, threshold]
  );

  const activeCertificate: AuditCertificate = useMemo(() => {
    if (mode === "live" && liveCertificate) {
      return liveCertificate;
    }
    const found = RED_TEAM_SCENARIOS.find((s) => s.id === activeScenarioId);
    return found ? found.certificate : APPROVED_CERTIFICATE;
  }, [mode, liveCertificate, activeScenarioId]);

  const activeScan: ScanResponse =
    mode === "live" && liveScan ? liveScan : offlineScan;

  const selectedScanItem = useMemo(
    () =>
      activeScan.results.find((r) => r.symbol === selectedSymbol) ??
      activeScan.results[0],
    [activeScan, selectedSymbol]
  );

  const effectiveSymbol = selectedScanItem?.symbol ?? DEFAULT_SYMBOLS[0];

  const baselineValues = useMemo(
    () => getBaselineFeatures(effectiveSymbol),
    [effectiveSymbol]
  );

  const offlineWhatIf = useMemo(
    () =>
      runOfflineWhatIf(effectiveSymbol, asOfTime, overrideValues, threshold),
    [effectiveSymbol, asOfTime, overrideValues, threshold]
  );

  const activeWhatIf: WhatIfResult | null =
    mode === "live" ? liveWhatIf : offlineWhatIf;

  const handleSelectSymbol = useCallback((symbol: string) => {
    setSelectedSymbol(symbol);
    setOverrideValues(getBaselineFeatures(symbol));
    setHasEditedOverrides(false);
    setLiveWhatIf(null);
  }, []);

  const handleLoadOfflineDemo = useCallback(() => {
    setMode("offline");
    setApiError(null);
    setActiveScenarioId("planted_edge_sandbox");
    setLiveWhatIf(null);
    setOverrideValues(getBaselineFeatures(DEFAULT_SYMBOLS[0]));
    setSelectedSymbol(DEFAULT_SYMBOLS[0]);
    setHasEditedOverrides(false);
  }, []);

  const handleConnectLive = useCallback(
    async (overrideThreshold?: number) => {
      const effectiveThreshold = overrideThreshold ?? threshold;
      setMode("live");
      setApiError(null);
      setIsLoadingLive(true);
      try {
        const [cert, scanResp] = await Promise.all([
          fetchCertificate(apiBaseUrl),
          postScan(apiBaseUrl, {
            symbols: DEFAULT_SYMBOLS,
            as_of_time: asOfTime,
            threshold: effectiveThreshold,
            include_shap: true,
            include_what_if: true,
          }),
        ]);
        setLiveCertificate(cert);
        setLiveScan(scanResp);
        setLiveWhatIf(null);
        if (scanResp.results.length > 0) {
          const firstSym = scanResp.results[0].symbol;
          setSelectedSymbol(firstSym);
          setOverrideValues(getBaselineFeatures(firstSym));
          setHasEditedOverrides(false);
        }
      } catch (err) {
        const msg =
          err instanceof PitGateApiError
            ? err.message
            : "Unexpected error connecting to PitGate API.";
        setApiError(msg);
      } finally {
        setIsLoadingLive(false);
      }
    },
    [apiBaseUrl, asOfTime, threshold]
  );

  const handleThresholdChange = useCallback(
    (nextThreshold: number) => {
      setThreshold(nextThreshold);
      if (mode === "live" && liveScan) {
        setLiveScan({
          ...liveScan,
          results: liveScan.results.map((item) => ({
            ...item,
            passed_funnel: item.calibrated_score >= nextThreshold,
          })),
          passed_count: liveScan.results.filter(
            (i) => i.calibrated_score >= nextThreshold
          ).length,
          filtered_count: liveScan.results.filter(
            (i) => i.calibrated_score < nextThreshold
          ).length,
        });
      }
    },
    [mode, liveScan]
  );

  const handleChangeFeature = useCallback((name: string, value: number) => {
    setOverrideValues((prev) => ({ ...prev, [name]: value }));
    setHasEditedOverrides(true);
  }, []);

  const handleResetOverrides = useCallback(() => {
    setOverrideValues(getBaselineFeatures(effectiveSymbol));
    setHasEditedOverrides(false);
    setLiveWhatIf(null);
  }, [effectiveSymbol]);

  const handleRunLiveWhatIf = useCallback(async () => {
    setApiError(null);
    setIsSubmittingWhatIf(true);
    try {
      const resp = await postWhatIf(apiBaseUrl, {
        symbol: effectiveSymbol,
        as_of_time: asOfTime,
        overrides: overrideValues,
        threshold,
      });
      setLiveWhatIf(resp);
    } catch (err) {
      const msg =
        err instanceof PitGateApiError
          ? err.message
          : "Failed to evaluate POST /v1/what-if.";
      setApiError(msg);
    } finally {
      setIsSubmittingWhatIf(false);
    }
  }, [apiBaseUrl, effectiveSymbol, asOfTime, overrideValues, threshold]);

  useEffect(() => {
    const win = window as PitGateWindow;
    win.__PITGATE_BRIDGE__ = {
      getAuditCertificate: () => ({
        mode,
        as_of_time: asOfTime,
        threshold,
        certificate: activeCertificate,
        eas_attestation: CONFIRMED_REAL_MARKET_4H_ATTESTATION,
      }),
      runFunnelScan: (args) => {
        const nextThreshold =
          typeof args?.threshold === "number" &&
          args.threshold >= 0.05 &&
          args.threshold <= 0.99
            ? args.threshold
            : threshold;
        if (nextThreshold !== threshold) {
          handleThresholdChange(nextThreshold);
        }
        const scanData =
          mode === "live" && liveScan
            ? {
                ...liveScan,
                results: liveScan.results.map((item) => ({
                  ...item,
                  passed_funnel: item.calibrated_score >= nextThreshold,
                })),
                passed_count: liveScan.results.filter(
                  (i) => i.calibrated_score >= nextThreshold
                ).length,
                filtered_count: liveScan.results.filter(
                  (i) => i.calibrated_score < nextThreshold
                ).length,
              }
            : buildOfflineScanResponse(asOfTime, nextThreshold);
        const requestedSymbol =
          typeof args?.symbol === "string" &&
          scanData.results.some((r) => r.symbol === args.symbol)
            ? args.symbol
            : effectiveSymbol;
        if (requestedSymbol !== selectedSymbol) {
          handleSelectSymbol(requestedSymbol);
        }
        return {
          mode,
          as_of_time: asOfTime,
          threshold: nextThreshold,
          selected_symbol: requestedSymbol,
          scan: scanData,
        };
      },
      runWhatIfScenario: (args) => {
        const targetSymbol =
          typeof args?.symbol === "string" && args.symbol.trim().length > 0
            ? args.symbol.trim()
            : effectiveSymbol;
        const base = getBaselineFeatures(targetSymbol);
        const mergedOverrides: Record<string, number> = {
          ...base,
          ...(args?.overrides ?? overrideValues),
        };
        const result = runOfflineWhatIf(
          targetSymbol,
          asOfTime,
          mergedOverrides,
          threshold
        );
        return {
          mode,
          as_of_time: asOfTime,
          symbol: targetSymbol,
          threshold,
          result,
        };
      },
    };
    return () => {
      delete win.__PITGATE_BRIDGE__;
    };
  }, [
    mode,
    asOfTime,
    threshold,
    activeCertificate,
    liveScan,
    effectiveSymbol,
    selectedSymbol,
    overrideValues,
    handleThresholdChange,
    handleSelectSymbol,
  ]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      {/* Top Navigation & Connection Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-950/90">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600 text-white shadow-sm">
              <Shield className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-900 dark:text-white">
                  PitGate
                </h1>
                <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                  v0.2
                </span>
                <a
                  href={CONFIRMED_REAL_MARKET_4H_ATTESTATION.easscanUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 transition hover:bg-emerald-500/20 dark:text-emerald-300"
                >
                  <Link2 className="h-2.5 w-2.5" />
                  Base Sepolia EAS
                  <ExternalLink className="h-2.5 w-2.5" />
                </a>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Deterministic Overfitting Firewall &amp; Explainable Pre-LLM
                Middleware
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleLoadOfflineDemo}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === "offline"
                  ? "bg-emerald-600 text-white shadow-sm"
                  : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              }`}
            >
              <Database className="h-3.5 w-3.5" />
              Load Sample Dataset (Offline Demo)
            </button>

            <div className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 p-1 dark:border-slate-700 dark:bg-slate-900">
              <input
                type="url"
                aria-label="PitGate API Base URL"
                value={apiBaseUrl}
                onChange={(e) => setApiBaseUrl(e.target.value)}
                placeholder="https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run"
                className="w-44 bg-transparent px-2 py-1 font-mono text-xs text-slate-800 outline-none dark:text-slate-100 sm:w-52"
              />
              <button
                type="button"
                disabled={isLoadingLive}
                onClick={() => void handleConnectLive()}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-semibold transition ${
                  mode === "live"
                    ? "bg-sky-600 text-white"
                    : "bg-slate-200 text-slate-800 hover:bg-slate-300 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                <Radio className="h-3.5 w-3.5" />
                {isLoadingLive ? "Connecting..." : "Connect Live API"}
              </button>
            </div>

            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-label="Toggle color theme"
              className="rounded-lg border border-slate-200 bg-white p-2 text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              {darkMode ? (
                <Sun className="h-4 w-4" />
              ) : (
                <Moon className="h-4 w-4" />
              )}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        {/* Primary View Tabs */}
        <div
          role="tablist"
          aria-label="PitGate workspace views"
          className="inline-flex rounded-xl border border-slate-200 bg-white p-1 dark:border-slate-800 dark:bg-slate-900"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "dashboard"}
            onClick={() => setActiveTab("dashboard")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
              activeTab === "dashboard"
                ? "bg-emerald-600 text-white shadow-sm"
                : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
            }`}
          >
            <LayoutDashboard className="h-3.5 w-3.5" />
            Funnel &amp; Audit Dashboard
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "verifier"}
            onClick={() => setActiveTab("verifier")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
              activeTab === "verifier"
                ? "bg-emerald-600 text-white shadow-sm"
                : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
            }`}
          >
            <FileCheck2 className="h-3.5 w-3.5" />
            WebCrypto SHA-256 Verifier
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "eas"}
            onClick={() => setActiveTab("eas")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
              activeTab === "eas"
                ? "bg-emerald-600 text-white shadow-sm"
                : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
            }`}
          >
            <Link2 className="h-3.5 w-3.5" />
            Base Sepolia EAS
          </button>
        </div>

        {activeTab === "verifier" ? (
          <CertificateVerifier />
        ) : activeTab === "eas" ? (
          <EasAttestationPanel activeCertificate={activeCertificate} />
        ) : (
          <>
            {/* Point-in-Time Status Strip */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-900/70">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5 font-medium text-slate-700 dark:text-slate-200">
              <span
                className={`h-2 w-2 rounded-full ${
                  mode === "offline"
                    ? "bg-emerald-500"
                    : apiError
                      ? "bg-rose-500"
                      : "bg-sky-500"
                }`}
              />
              Mode:{" "}
              {mode === "offline"
                ? "Offline Demo (Embedded Benchmark Fixture)"
                : `Live API (${apiBaseUrl})`}
            </span>
            <span className="text-slate-300 dark:text-slate-700">|</span>
            <label className="flex items-center gap-2 text-slate-500 dark:text-slate-400">
              <span>Mandatory Point-in-Time as_of_time (UTC):</span>
              <input
                type="text"
                value={asOfTime}
                onChange={(e) => setAsOfTime(e.target.value)}
                className="w-44 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              />
            </label>
          </div>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
            Fail-Closed · Zero-Pickle · Zero-LLM Middleware
          </span>
        </div>

        {/* Clean Live API Error Banner with 1-click Offline Demo fallback */}
        {apiError && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-xs text-red-800 dark:border-red-800/70 dark:bg-red-950/60 dark:text-red-200"
          >
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" />
              <div>
                <div className="font-semibold">
                  Live API Unavailable or Fail-Closed
                </div>
                <p className="mt-0.5 font-mono text-[11px] opacity-90">
                  {apiError}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={handleLoadOfflineDemo}
              className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-500"
            >
              Load Sample Dataset (Offline Demo)
            </button>
          </div>
        )}

        {/* Panel 1: Firewall Audit Badge & Certificate Panel */}
        <CertificatePanel
          certificate={activeCertificate}
          mode={mode}
          scenarios={RED_TEAM_SCENARIOS}
          activeScenarioId={activeScenarioId}
          onSelectScenario={setActiveScenarioId}
        />

        {/* Panel 2: Asset Funnel Ranking Table */}
        <FunnelTable
          scan={activeScan}
          threshold={threshold}
          selectedSymbol={effectiveSymbol}
          onThresholdChange={handleThresholdChange}
          onSelectSymbol={handleSelectSymbol}
          isLoading={isLoadingLive}
        />

        {/* Panels 3 & 4: 4-Cluster C++ SHAP + Bounded [p05, p95] What-If Simulator */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <ClusterShapChart
            symbol={effectiveSymbol}
            baseClusterShap={selectedScanItem?.cluster_shap ?? {}}
            simulatedClusterShap={
              hasEditedOverrides && activeWhatIf
                ? activeWhatIf.new_cluster_shap
                : null
            }
          />

          <WhatIfSimulator
            symbol={effectiveSymbol}
            mode={mode}
            features={WHAT_IF_FEATURES}
            baselineValues={baselineValues}
            overrideValues={overrideValues}
            result={
              activeWhatIf ?? {
                symbol: effectiveSymbol,
                as_of_time: asOfTime,
                certificate_sha256: activeCertificate.certificate_sha256,
                threshold,
                regime: selectedScanItem?.regime ?? "normal",
                base_score: selectedScanItem?.calibrated_score ?? 0.5,
                new_score: selectedScanItem?.calibrated_score ?? 0.5,
                score_delta: 0,
                base_passed_funnel: selectedScanItem?.passed_funnel ?? false,
                new_passed_funnel: selectedScanItem?.passed_funnel ?? false,
                decision_flipped: false,
                original_overrides: {},
                clamped_overrides: {},
                was_clamped: {},
                base_cluster_shap: selectedScanItem?.cluster_shap ?? {},
                new_cluster_shap: selectedScanItem?.cluster_shap ?? {},
                flip_thresholds: selectedScanItem?.what_if_thresholds ?? {},
              }
            }
            threshold={threshold}
            isSubmitting={isSubmittingWhatIf}
            onChangeFeature={handleChangeFeature}
            onReset={handleResetOverrides}
            onRunLiveWhatIf={() => void handleRunLiveWhatIf()}
          />
        </div>

        {/* Panel 5: Optional Client-Side BYO-LLM Explainer (Zero-LLM Server, Opt-In) */}
        <ByoLlmPanel
          certificate={activeCertificate}
          selectedScanItem={selectedScanItem}
          whatIfResult={activeWhatIf}
          asOfTime={asOfTime}
          threshold={threshold}
        />
          </>
        )}
      </main>
    </div>
  );
}
