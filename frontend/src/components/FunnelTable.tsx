import { Filter, Layers, Sparkles } from "lucide-react";
import type { ScanItem, ScanResponse } from "../types/pitgate";

interface FunnelTableProps {
  scan: ScanResponse;
  threshold: number;
  selectedSymbol: string;
  onThresholdChange: (value: number) => void;
  onSelectSymbol: (symbol: string) => void;
  isLoading: boolean;
}

const REGIME_STYLES: Record<string, string> = {
  low_vol:
    "bg-sky-500/10 text-sky-700 ring-1 ring-sky-500/25 dark:text-sky-300",
  normal:
    "bg-slate-500/10 text-slate-700 ring-1 ring-slate-500/25 dark:text-slate-300",
  high_vol:
    "bg-amber-500/15 text-amber-700 ring-1 ring-amber-500/30 dark:text-amber-300",
};

function dominantCluster(item: ScanItem): string {
  const entries = Object.entries(item.cluster_shap);
  if (entries.length === 0) return "—";
  entries.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const [name, val] = entries[0];
  const sign = val >= 0 ? "+" : "";
  return `${name} (${sign}${val.toFixed(2)})`;
}

export function FunnelTable({
  scan,
  threshold,
  selectedSymbol,
  onThresholdChange,
  onSelectSymbol,
  isLoading,
}: FunnelTableProps) {
  const total = scan.results.length;
  const filterRate = total > 0 ? scan.filtered_count / total : 0;

  // Illustrative downstream savings per 10,000 candidate scans (matches BENCHMARK.md:
  // 2,400 tokens/call and $0.012/call baseline vs PitGate $0.00 middleware cost)
  const baselineCalls = 10_000;
  const savedCalls = Math.round(baselineCalls * filterRate);
  const savedTokensM = ((savedCalls * 2_400) / 1_000_000).toFixed(1);
  const savedDollars = (savedCalls * 0.012).toFixed(2);

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/90">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Filter className="h-4 w-4 text-emerald-500" />
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Pre-LLM Asset Funnel Ranking
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Calibrated LightGBM probabilities at{" "}
            <span className="font-mono">{scan.as_of_time}</span>. Click a row to
            inspect C++ SHAP &amp; bounded What-If.
          </p>
        </div>

        <div className="w-full max-w-xs rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/70">
          <div className="flex items-center justify-between text-xs">
            <label
              htmlFor="funnel-threshold"
              className="font-medium text-slate-600 dark:text-slate-300"
            >
              Funnel Threshold
            </label>
            <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
              {threshold.toFixed(2)}
            </span>
          </div>
          <input
            id="funnel-threshold"
            type="range"
            min={0.05}
            max={0.95}
            step={0.01}
            value={threshold}
            onChange={(e) => onThresholdChange(Number(e.target.value))}
            className="mt-2 w-full cursor-pointer"
          />
          <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
            <span>0.05 (Permissive)</span>
            <span>0.95 (Strict)</span>
          </div>
        </div>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-slate-50/80 px-3.5 py-2.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Funnel Elimination Rate
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono text-xl font-bold text-emerald-600 dark:text-emerald-400">
              {(filterRate * 100).toFixed(1)}%
            </span>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              ({scan.filtered_count}/{total} filtered · {scan.passed_count} pass)
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50/80 px-3.5 py-2.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
            <Sparkles className="h-3.5 w-3.5 text-sky-500" />
            Est. Downstream Tokens Saved
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono text-xl font-bold text-slate-900 dark:text-slate-100">
              {savedTokensM}M
            </span>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              tokens / 10k scans
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50/80 px-3.5 py-2.5 dark:border-slate-800 dark:bg-slate-950/60">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
            <Layers className="h-3.5 w-3.5 text-emerald-500" />
            Est. Downstream Cost Avoided
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono text-xl font-bold text-slate-900 dark:text-slate-100">
              ${savedDollars}
            </span>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              / 10k scans (PitGate: $0.00)
            </span>
          </div>
        </div>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:text-slate-400">
              <th className="py-2.5 pr-3 font-medium">Symbol</th>
              <th className="px-3 py-2.5 font-medium">Calibrated Score</th>
              <th className="px-3 py-2.5 font-medium">Funnel Gate</th>
              <th className="px-3 py-2.5 font-medium">Regime</th>
              <th className="py-2.5 pl-3 font-medium">Top C++ SHAP Cluster</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
            {scan.results.map((item) => {
              const selected = item.symbol === selectedSymbol;
              const pct = Math.round(item.calibrated_score * 100);
              return (
                <tr
                  key={item.symbol}
                  onClick={() => onSelectSymbol(item.symbol)}
                  className={`cursor-pointer transition ${
                    selected
                      ? "bg-emerald-500/10 dark:bg-emerald-500/15"
                      : "hover:bg-slate-50 dark:hover:bg-slate-800/50"
                  }`}
                >
                  <td className="py-3 pr-3 font-mono font-semibold text-slate-900 dark:text-slate-100">
                    <div className="flex items-center gap-2">
                      <span
                        className={`h-2 w-2 rounded-full ${
                          selected ? "bg-emerald-500" : "bg-transparent"
                        }`}
                      />
                      {item.symbol}
                    </div>
                  </td>
                  <td className="px-3 py-3">
                    <div className="flex items-center gap-3">
                      <span className="w-12 font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
                        {item.calibrated_score.toFixed(3)}
                      </span>
                      <div className="h-2 w-28 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                        <div
                          className={`h-full rounded-full transition-all ${
                            item.passed_funnel
                              ? "bg-emerald-500"
                              : "bg-slate-400 dark:bg-slate-600"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  </td>
                  <td className="px-3 py-3">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold tracking-wide ${
                        item.passed_funnel
                          ? "bg-emerald-500/15 text-emerald-700 ring-1 ring-emerald-500/30 dark:text-emerald-300"
                          : "bg-slate-200/80 text-slate-600 dark:bg-slate-800 dark:text-slate-400"
                      }`}
                    >
                      {item.passed_funnel ? "PASSED" : "FILTERED"}
                    </span>
                  </td>
                  <td className="px-3 py-3">
                    <span
                      className={`inline-flex rounded-md px-2 py-0.5 font-mono text-[11px] ${
                        REGIME_STYLES[item.regime] ?? REGIME_STYLES.normal
                      }`}
                    >
                      {item.regime}
                    </span>
                  </td>
                  <td className="py-3 pl-3 font-mono text-xs text-slate-600 dark:text-slate-300">
                    {dominantCluster(item)}
                  </td>
                </tr>
              );
            })}
            {scan.results.length === 0 && (
              <tr>
                <td
                  colSpan={5}
                  className="py-8 text-center text-xs text-slate-500 dark:text-slate-400"
                >
                  {isLoading
                    ? "Running Point-in-Time scan..."
                    : "No symbols returned for this scan."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
