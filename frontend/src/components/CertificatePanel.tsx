import {
  CheckCircle2,
  Cpu,
  Fingerprint,
  Info,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type {
  AuditCertificate,
  OperatingMode,
  RedTeamScenario,
} from "../types/pitgate";

interface CertificatePanelProps {
  certificate: AuditCertificate;
  mode: OperatingMode;
  scenarios: RedTeamScenario[];
  activeScenarioId: string;
  onSelectScenario: (id: string) => void;
}

function shortHash(hash: string): string {
  if (hash.length <= 18) return hash;
  return `${hash.slice(0, 10)}…${hash.slice(-8)}`;
}

interface MetricTileProps {
  label: string;
  value: string;
  hint: string;
  ok: boolean;
}

function MetricTile({ label, value, hint, ok }: MetricTileProps) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/80 p-3 dark:border-slate-800 dark:bg-slate-900/70">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
          {label}
        </span>
        <span
          className={`h-2 w-2 rounded-full ${
            ok ? "bg-emerald-500" : "bg-rose-500"
          }`}
          title={ok ? "Within policy threshold" : "Policy gate violation"}
        />
      </div>
      <div className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-slate-100">
        {value}
      </div>
      <div className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
        {hint}
      </div>
    </div>
  );
}

export function CertificatePanel({
  certificate,
  mode,
  scenarios,
  activeScenarioId,
  onSelectScenario,
}: CertificatePanelProps) {
  const isApproved = certificate.status === "APPROVED";
  const m = certificate.metrics;

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/90">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <div
            className={`flex h-11 w-11 items-center justify-center rounded-xl ${
              isApproved
                ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                : "bg-rose-500/15 text-rose-600 dark:text-rose-400"
            }`}
          >
            {isApproved ? (
              <ShieldCheck className="h-6 w-6" />
            ) : (
              <ShieldAlert className="h-6 w-6" />
            )}
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Firewall Audit Certificate
              </h2>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold tracking-wide ${
                  isApproved
                    ? "bg-emerald-500/15 text-emerald-700 ring-1 ring-emerald-500/30 dark:text-emerald-300"
                    : "bg-rose-500/15 text-rose-700 ring-1 ring-rose-500/30 dark:text-rose-300"
                }`}
              >
                {isApproved ? (
                  <CheckCircle2 className="h-3.5 w-3.5" />
                ) : (
                  <XCircle className="h-3.5 w-3.5" />
                )}
                {certificate.status}
              </span>
              <span className="inline-flex items-center gap-1 rounded-full bg-sky-500/10 px-2.5 py-0.5 text-xs font-medium text-sky-700 ring-1 ring-sky-500/25 dark:text-sky-300">
                <Cpu className="h-3.5 w-3.5" />
                Zero-LLM Runtime ($0.00)
              </span>
            </div>
            <p className="mt-0.5 font-mono text-xs text-slate-500 dark:text-slate-400">
              Model: {certificate.model_id} · Issued {certificate.issued_at_utc}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs text-slate-600 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-300">
          <Fingerprint className="h-3.5 w-3.5 text-slate-400" />
          <span className="text-slate-400">SHA-256:</span>
          <span title={certificate.certificate_sha256}>
            {shortHash(certificate.certificate_sha256)}
          </span>
        </div>
      </div>

      {mode === "offline" && (
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 dark:border-slate-800/80">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Benchmark Audit Comparison:
          </span>
          {scenarios.map((scenario) => {
            const active = scenario.id === activeScenarioId;
            const approved = scenario.certificate.status === "APPROVED";
            return (
              <button
                key={scenario.id}
                type="button"
                onClick={() => onSelectScenario(scenario.id)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                  active
                    ? approved
                      ? "bg-emerald-600 text-white shadow-sm"
                      : "bg-rose-600 text-white shadow-sm"
                    : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800/70 dark:text-slate-300 dark:hover:bg-slate-800"
                }`}
              >
                {scenario.label}
              </button>
            );
          })}
        </div>
      )}

      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <MetricTile
          label="PBO"
          value={m.pbo.toFixed(3)}
          hint="Gate <= 0.200"
          ok={m.pbo <= 0.2}
        />
        <MetricTile
          label="DSR"
          value={m.dsr.toFixed(3)}
          hint="Gate >= 0.950"
          ok={m.dsr >= 0.95}
        />
        <MetricTile
          label="BSS"
          value={m.bss.toFixed(3)}
          hint="Gate >= 0.000"
          ok={m.bss >= 0.0}
        />
        <MetricTile
          label="ECE"
          value={m.ece.toFixed(3)}
          hint="Gate <= 0.050"
          ok={m.ece <= 0.05}
        />
        <MetricTile
          label="Spiegelhalter Z"
          value={m.spiegelhalter_z.toFixed(2)}
          hint="Gate |Z| <= 1.96"
          ok={Math.abs(m.spiegelhalter_z) <= 1.96}
        />
        <MetricTile
          label="Holdout AUC"
          value={m.holdout_auc.toFixed(3)}
          hint={`Sharpe ${m.holdout_sharpe.toFixed(2)}`}
          ok={m.holdout_auc >= 0.55}
        />
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-medium text-slate-500 dark:text-slate-400">
            Gate Decisions:
          </span>
          {certificate.reasons.map((reason) => (
            <span
              key={reason}
              className={`rounded-md px-2 py-0.5 font-mono text-[11px] ${
                isApproved
                  ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "bg-rose-500/10 text-rose-700 dark:text-rose-300"
              }`}
            >
              {reason}
            </span>
          ))}
        </div>
        <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
          Schema: {shortHash(certificate.feature_schema_sha256)} · Artifact:{" "}
          {shortHash(certificate.artifact_sha256)}
        </div>
      </div>

      <div className="mt-3 flex items-center gap-2 rounded-lg border border-amber-500/25 bg-amber-500/5 px-3 py-2 text-xs text-amber-800 dark:text-amber-200">
        <Info className="h-4 w-4 shrink-0 text-amber-500" />
        <span>
          <strong>Synthetic Sandbox Notice:</strong>{" "}
          <code className="font-mono">planted_edge_sandbox</code> is a controlled
          synthetic end-to-end validation package verifying firewall gating and
          calibration integrity — it makes no claim of live-market alpha.
        </span>
      </div>
    </section>
  );
}
