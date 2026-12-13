import { ArrowRight, RefreshCw, SlidersHorizontal, Zap } from "lucide-react";
import type {
  FeatureSpec,
  OperatingMode,
  WhatIfResult,
} from "../types/pitgate";

interface WhatIfSimulatorProps {
  symbol: string;
  mode: OperatingMode;
  features: readonly FeatureSpec[];
  baselineValues: Record<string, number>;
  overrideValues: Record<string, number>;
  result: WhatIfResult | null;
  threshold: number;
  isSubmitting: boolean;
  onChangeFeature: (featureName: string, value: number) => void;
  onReset: () => void;
  onRunLiveWhatIf: () => void;
}

export function WhatIfSimulator({
  symbol,
  mode,
  features,
  baselineValues,
  overrideValues,
  result,
  threshold,
  isSubmitting,
  onChangeFeature,
  onReset,
  onRunLiveWhatIf,
}: WhatIfSimulatorProps) {
  const baseScore = result?.base_score ?? 0.5;
  const newScore = result?.new_score ?? baseScore;
  const scoreDelta = result?.score_delta ?? 0;
  const flipped = result?.decision_flipped ?? false;
  const flipThresholds = result?.flip_thresholds ?? {};

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/90">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4 text-emerald-500" />
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Bounded [p05, p95] What-If Simulator
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Clamped strictly to dev empirical [p05, p95] support for{" "}
            <span className="font-mono font-semibold text-slate-700 dark:text-slate-200">
              {symbol}
            </span>{" "}
            (threshold {threshold.toFixed(2)}).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onReset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Reset
          </button>
          {mode === "live" && (
            <button
              type="button"
              disabled={isSubmitting}
              onClick={onRunLiveWhatIf}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
            >
              <Zap className="h-3.5 w-3.5" />
              {isSubmitting ? "Evaluating..." : "Run POST /v1/what-if"}
            </button>
          )}
        </div>
      </div>

      {/* Live Score Transition Summary */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 p-3.5 dark:border-slate-800 dark:bg-slate-950/70">
        <div className="flex items-center gap-3">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Base Score
            </div>
            <div className="font-mono text-lg font-bold text-slate-700 dark:text-slate-200">
              {baseScore.toFixed(3)}
            </div>
          </div>
          <ArrowRight className="h-4 w-4 text-slate-400" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Simulated Score
            </div>
            <div className="flex items-baseline gap-2">
              <span className="font-mono text-lg font-bold text-slate-900 dark:text-white">
                {newScore.toFixed(3)}
              </span>
              <span
                className={`font-mono text-xs font-semibold ${
                  scoreDelta >= 0
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-rose-600 dark:text-rose-400"
                }`}
              >
                ({scoreDelta >= 0 ? "+" : ""}
                {scoreDelta.toFixed(3)})
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
              result?.new_passed_funnel
                ? "bg-emerald-500/15 text-emerald-700 ring-1 ring-emerald-500/30 dark:text-emerald-300"
                : "bg-slate-200 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
            }`}
          >
            {result?.new_passed_funnel ? "PASSED" : "FILTERED"}
          </span>
          {flipped && (
            <span className="rounded-full bg-amber-500/20 px-2.5 py-1 text-xs font-semibold text-amber-800 ring-1 ring-amber-500/40 dark:text-amber-300">
              DECISION FLIPPED
            </span>
          )}
        </div>
      </div>

      {/* Bounded [p05, p95] Feature Sliders */}
      <div className="mt-4 space-y-3.5">
        {features.map((feat) => {
          const baseVal = baselineValues[feat.name] ?? (feat.p05 + feat.p95) / 2;
          const currentVal = overrideValues[feat.name] ?? baseVal;
          const flipVal = flipThresholds[feat.name];
          const clamped = result?.was_clamped?.[feat.name] ?? false;

          return (
            <div
              key={feat.name}
              className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 dark:border-slate-800/80 dark:bg-slate-950/40"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div>
                  <span className="font-medium text-slate-800 dark:text-slate-100">
                    {feat.label}
                  </span>{" "}
                  <span className="font-mono text-[11px] text-slate-400">
                    ({feat.name})
                  </span>
                </div>
                <div className="flex items-center gap-2 font-mono">
                  <span className="text-[11px] text-slate-400">
                    base {baseVal.toFixed(3)}
                  </span>
                  <span className="rounded bg-slate-200/80 px-1.5 py-0.5 text-xs font-semibold text-slate-900 dark:bg-slate-800 dark:text-slate-100">
                    {currentVal.toFixed(3)}
                  </span>
                  {clamped && (
                    <span className="text-[10px] font-semibold text-amber-600 dark:text-amber-400">
                      CLAMPED
                    </span>
                  )}
                </div>
              </div>

              <input
                type="range"
                min={feat.p05}
                max={feat.p95}
                step={feat.step}
                value={Math.min(feat.p95, Math.max(feat.p05, currentVal))}
                onChange={(e) =>
                  onChangeFeature(feat.name, Number(e.target.value))
                }
                className="mt-2 w-full cursor-pointer"
              />

              <div className="mt-1 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                <span>p05: {feat.p05.toFixed(3)}</span>
                {flipVal !== undefined ? (
                  <button
                    type="button"
                    onClick={() => onChangeFeature(feat.name, flipVal)}
                    className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800 transition hover:bg-amber-500/25 dark:text-amber-300"
                    title="Click to jump to closest single-feature decision flip threshold"
                  >
                    flip_threshold: {flipVal.toFixed(3)}
                  </button>
                ) : (
                  <span className="text-[10px] text-slate-400">
                    no flip inside [p05, p95]
                  </span>
                )}
                <span>p95: {feat.p95.toFixed(3)}</span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
