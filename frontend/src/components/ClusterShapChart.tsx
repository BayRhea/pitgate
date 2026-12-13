import { BarChart3 } from "lucide-react";
import { ECONOMIC_CLUSTERS } from "../types/pitgate";

interface ClusterShapChartProps {
  symbol: string;
  baseClusterShap: Record<string, number>;
  simulatedClusterShap?: Record<string, number> | null;
}

export function ClusterShapChart({
  symbol,
  baseClusterShap,
  simulatedClusterShap,
}: ClusterShapChartProps) {
  const activeShap = simulatedClusterShap ?? baseClusterShap;
  const isSimulated = simulatedClusterShap !== null && simulatedClusterShap !== undefined;

  const maxAbs = Math.max(
    0.25,
    ...ECONOMIC_CLUSTERS.map((c) => Math.abs(activeShap[c] ?? 0)),
    ...ECONOMIC_CLUSTERS.map((c) => Math.abs(baseClusterShap[c] ?? 0))
  );

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/90">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-emerald-500" />
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              4-Cluster Native C++ SHAP
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Exact LightGBM TreeSHAP log-odds contributions for{" "}
            <span className="font-mono font-semibold text-slate-700 dark:text-slate-200">
              {symbol}
            </span>
          </p>
        </div>
        {isSimulated && (
          <span className="rounded-full bg-indigo-500/15 px-2.5 py-0.5 text-[11px] font-medium text-indigo-700 ring-1 ring-indigo-500/30 dark:text-indigo-300">
            Showing What-If Perturbed SHAP
          </span>
        )}
      </div>

      <div className="mt-5 space-y-4">
        {ECONOMIC_CLUSTERS.map((cluster) => {
          const val = activeShap[cluster] ?? 0;
          const baseVal = baseClusterShap[cluster] ?? 0;
          const delta = val - baseVal;
          const widthPct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
          const isPositive = val >= 0;

          return (
            <div key={cluster} className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700 dark:text-slate-200">
                  {cluster}
                </span>
                <div className="flex items-center gap-2 font-mono">
                  <span
                    className={`font-semibold ${
                      isPositive
                        ? "text-emerald-600 dark:text-emerald-400"
                        : "text-rose-600 dark:text-rose-400"
                    }`}
                  >
                    {val >= 0 ? "+" : ""}
                    {val.toFixed(3)}
                  </span>
                  {isSimulated && Math.abs(delta) > 1e-4 && (
                    <span className="text-[11px] text-slate-400">
                      ({delta >= 0 ? "+" : ""}
                      {delta.toFixed(3)})
                    </span>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 items-center gap-0 rounded-lg bg-slate-100 p-1 dark:bg-slate-950/80">
                {/* Negative half (right-aligned) */}
                <div className="flex justify-end border-r border-slate-300 pr-0.5 dark:border-slate-700">
                  {!isPositive ? (
                    <div
                      className="h-4 rounded-l bg-rose-500/85 transition-all duration-200"
                      style={{ width: `${widthPct}%` }}
                    />
                  ) : (
                    <div className="h-4 w-0" />
                  )}
                </div>

                {/* Positive half (left-aligned) */}
                <div className="flex justify-start pl-0.5">
                  {isPositive ? (
                    <div
                      className="h-4 rounded-r bg-emerald-500/85 transition-all duration-200"
                      style={{ width: `${widthPct}%` }}
                    />
                  ) : (
                    <div className="h-4 w-0" />
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-rose-500/85" />
          Negative contribution (filters out)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-emerald-500/85" />
          Positive contribution (passes funnel)
        </span>
      </div>
    </section>
  );
}
