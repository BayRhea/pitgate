import type {
  AuditCertificate,
  EconomicCluster,
  FeatureSpec,
  RedTeamScenario,
  ScanItem,
  ScanResponse,
  WhatIfResult,
} from "../types/pitgate";

export const SAMPLE_AS_OF_TIME = "2026-12-13T04:00:00Z";

export const FEATURE_SCHEMA_SHA256 =
  "8f4c2d1a9b7e3056c4f8a12e6d9b0347e5a2c8f1b6d490e3a7c5f2d8b1e4096a";

export const POLICY_SHA256 =
  "3a91e7c4d2b8f50619a4c7e2f8d3b6014e7a9c2f5d8b1036e9a4c7f2d5b80134";

export const APPROVED_CERTIFICATE: AuditCertificate = {
  certificate_version: "0.1",
  status: "APPROVED",
  model_id: "planted_edge_sandbox_lgbm_v0.1",
  feature_schema_sha256: FEATURE_SCHEMA_SHA256,
  policy_sha256: POLICY_SHA256,
  artifact_sha256:
    "7c3e9a1f5b2d8046e9c1a7f3d5b2084e6a9c1f3d7b5e2048a6c9f1d3e5b72049",
  metrics: {
    pbo: 0.067,
    dsr: 1.0,
    bss: 0.239,
    ece: 0.014,
    spiegelhalter_z: 0.42,
    purge_ratio: 0.084,
    avg_uniqueness: 0.612,
    holdout_sharpe: 40.29,
    holdout_auc: 0.777,
  },
  reasons: ["ALL_GATES_PASSED"],
  issued_at_utc: "2026-12-13T04:27:13Z",
  certificate_sha256:
    "b8416eb586ee4d07b4b483cfee7370cb297a7278f90255318b4b6bb4bf2995d8",
};

/**
 * Exact raw JSON verified by Python `pitgate.firewall.gate.verify_certificate_signature`
 * (preserves float lexeme `"dsr": 1.0` for 100% Python <-> WebCrypto SHA-256 parity).
 */
export const APPROVED_CERTIFICATE_RAW_JSON = `{
  "artifact_sha256": "7c3e9a1f5b2d8046e9c1a7f3d5b2084e6a9c1f3d7b5e2048a6c9f1d3e5b72049",
  "certificate_sha256": "b8416eb586ee4d07b4b483cfee7370cb297a7278f90255318b4b6bb4bf2995d8",
  "certificate_version": "0.1",
  "feature_schema_sha256": "8f4c2d1a9b7e3056c4f8a12e6d9b0347e5a2c8f1b6d490e3a7c5f2d8b1e4096a",
  "issued_at_utc": "2026-12-13T04:27:13Z",
  "metrics": {
    "avg_uniqueness": 0.612,
    "bss": 0.239,
    "dsr": 1.0,
    "ece": 0.014,
    "holdout_auc": 0.777,
    "holdout_sharpe": 40.29,
    "pbo": 0.067,
    "purge_ratio": 0.084,
    "spiegelhalter_z": 0.42
  },
  "model_id": "planted_edge_sandbox_lgbm_v0.1",
  "policy_sha256": "3a91e7c4d2b8f50619a4c7e2f8d3b6014e7a9c2f5d8b1036e9a4c7f2d5b80134",
  "reasons": [
    "ALL_GATES_PASSED"
  ],
  "status": "APPROVED"
}`;

export const RED_TEAM_SCENARIOS: RedTeamScenario[] = [
  {
    id: "planted_edge_sandbox",
    label: "planted_edge_sandbox (Causal)",
    category: "Synthetic Sandbox (Causal)",
    certificate: APPROVED_CERTIFICATE,
  },
  {
    id: "redteam_noise",
    label: "redteam_noise (Zero Edge)",
    category: "Red-Team (Zero Edge)",
    certificate: {
      certificate_version: "0.1",
      status: "REJECTED",
      model_id: "redteam_noise_lgbm_v0.1",
      feature_schema_sha256: FEATURE_SCHEMA_SHA256,
      policy_sha256: POLICY_SHA256,
      artifact_sha256:
        "11a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f80",
      metrics: {
        pbo: 1.0,
        dsr: 0.0,
        bss: -0.002,
        ece: 0.024,
        spiegelhalter_z: 1.18,
        purge_ratio: 0.084,
        avg_uniqueness: 0.608,
        holdout_sharpe: 0.0,
        holdout_auc: 0.5,
      },
      reasons: [
        "pbo_exceeded:1.0000>0.2000",
        "dsr_below_min:0.0000<0.9500",
        "bss_below_min:-0.0020<0.0000",
      ],
      issued_at_utc: "2026-12-13T04:27:10Z",
      certificate_sha256:
        "d59b24ce977c9ee5a89ecaf39ffbd3dde68793d55c6e33e1c2a5086da06d724b",
    },
  },
  {
    id: "redteam_lookahead_leak",
    label: "redteam_lookahead_leak",
    category: "Red-Team (Lookahead Leak)",
    certificate: {
      certificate_version: "0.1",
      status: "REJECTED",
      model_id: "redteam_lookahead_leak_lgbm_v0.1",
      feature_schema_sha256: FEATURE_SCHEMA_SHA256,
      policy_sha256: POLICY_SHA256,
      artifact_sha256:
        "22b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8092",
      metrics: {
        pbo: 0.0,
        dsr: 1.0,
        bss: -0.037,
        ece: 0.074,
        spiegelhalter_z: 3.14,
        purge_ratio: 0.084,
        avg_uniqueness: 0.61,
        holdout_sharpe: -3.41,
        holdout_auc: 0.527,
      },
      reasons: [
        "bss_below_min:-0.0368<0.0000",
        "ece_exceeded:0.0740>0.0500",
        "spiegelhalter_z_exceeded:3.1400>1.9600",
      ],
      issued_at_utc: "2026-12-13T04:27:11Z",
      certificate_sha256:
        "c5f3b6463af12e558e705f35b0c264f7c324d640f6a2581fdd883e3ad3907aa6",
    },
  },
  {
    id: "redteam_global_scaler",
    label: "redteam_global_scaler",
    category: "Red-Team (Global Scaler Leak)",
    certificate: {
      certificate_version: "0.1",
      status: "REJECTED",
      model_id: "redteam_global_scaler_lgbm_v0.1",
      feature_schema_sha256: FEATURE_SCHEMA_SHA256,
      policy_sha256: POLICY_SHA256,
      artifact_sha256:
        "33c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a3",
      metrics: {
        pbo: 1.0,
        dsr: 0.0,
        bss: -0.003,
        ece: 0.048,
        spiegelhalter_z: 1.62,
        purge_ratio: 0.084,
        avg_uniqueness: 0.609,
        holdout_sharpe: 0.0,
        holdout_auc: 0.591,
      },
      reasons: [
        "leakage_canary_failed",
        "pbo_exceeded:1.0000>0.2000",
        "bss_below_min:-0.0030<0.0000",
      ],
      issued_at_utc: "2026-12-13T04:27:12Z",
      certificate_sha256:
        "07c6b0ec574b12649819393d77b3958a139048a12cf770cda111f5c7ae04ac3c",
    },
  },
];

export const WHAT_IF_FEATURES: readonly FeatureSpec[] = [
  {
    name: "ema_spread_8_24",
    label: "EMA Spread (8/24)",
    cluster: "Trend/Momentum",
    p05: -0.032,
    p95: 0.036,
    step: 0.001,
    unit: "ratio",
  },
  {
    name: "ret_4",
    label: "4-Bar Return",
    cluster: "Trend/Momentum",
    p05: -0.045,
    p95: 0.048,
    step: 0.001,
    unit: "log-ret",
  },
  {
    name: "rvol_12",
    label: "Realized Vol (12)",
    cluster: "Volatility/Range",
    p05: 0.004,
    p95: 0.038,
    step: 0.001,
    unit: "sigma",
  },
  {
    name: "vol_z_24",
    label: "Volume Z-Score (24)",
    cluster: "Volume/Liquidity",
    p05: -1.65,
    p95: 2.45,
    step: 0.05,
    unit: "z",
  },
  {
    name: "funding_z_24",
    label: "Funding Z-Score (24)",
    cluster: "Carry/Funding",
    p05: -1.9,
    p95: 2.1,
    step: 0.05,
    unit: "z",
  },
] as const;

interface SampleAssetProfile {
  symbol: string;
  baseScore: number;
  regime: "low_vol" | "normal" | "high_vol";
  clusterShap: Record<EconomicCluster, number>;
  baselineFeatures: Record<string, number>;
  sensitivities: Record<string, number>;
}

const SAMPLE_ASSETS: readonly SampleAssetProfile[] = [
  {
    symbol: "BTCUSDT",
    baseScore: 0.842,
    regime: "normal",
    clusterShap: {
      "Trend/Momentum": 0.94,
      "Volatility/Range": -0.18,
      "Volume/Liquidity": 0.41,
      "Carry/Funding": 0.27,
    },
    baselineFeatures: {
      ema_spread_8_24: 0.019,
      ret_4: 0.021,
      rvol_12: 0.014,
      vol_z_24: 1.15,
      funding_z_24: -0.65,
    },
    sensitivities: {
      ema_spread_8_24: 48.0,
      ret_4: 26.0,
      rvol_12: -42.0,
      vol_z_24: 0.42,
      funding_z_24: -0.55,
    },
  },
  {
    symbol: "ETHUSDT",
    baseScore: 0.718,
    regime: "normal",
    clusterShap: {
      "Trend/Momentum": 0.52,
      "Volatility/Range": 0.14,
      "Volume/Liquidity": 0.28,
      "Carry/Funding": -0.19,
    },
    baselineFeatures: {
      ema_spread_8_24: 0.011,
      ret_4: 0.012,
      rvol_12: 0.017,
      vol_z_24: 0.65,
      funding_z_24: 0.45,
    },
    sensitivities: {
      ema_spread_8_24: 46.0,
      ret_4: 24.0,
      rvol_12: -38.0,
      vol_z_24: 0.38,
      funding_z_24: -0.52,
    },
  },
  {
    symbol: "SOLUSDT",
    baseScore: 0.564,
    regime: "high_vol",
    clusterShap: {
      "Trend/Momentum": 0.61,
      "Volatility/Range": -0.49,
      "Volume/Liquidity": 0.34,
      "Carry/Funding": -0.22,
    },
    baselineFeatures: {
      ema_spread_8_24: 0.008,
      ret_4: 0.015,
      rvol_12: 0.029,
      vol_z_24: 0.9,
      funding_z_24: 0.75,
    },
    sensitivities: {
      ema_spread_8_24: 45.0,
      ret_4: 25.0,
      rvol_12: -50.0,
      vol_z_24: 0.4,
      funding_z_24: -0.48,
    },
  },
  {
    symbol: "AVAXUSDT",
    baseScore: 0.438,
    regime: "high_vol",
    clusterShap: {
      "Trend/Momentum": -0.16,
      "Volatility/Range": -0.38,
      "Volume/Liquidity": 0.19,
      "Carry/Funding": 0.08,
    },
    baselineFeatures: {
      ema_spread_8_24: -0.006,
      ret_4: -0.009,
      rvol_12: 0.026,
      vol_z_24: 0.25,
      funding_z_24: -0.15,
    },
    sensitivities: {
      ema_spread_8_24: 44.0,
      ret_4: 24.0,
      rvol_12: -45.0,
      vol_z_24: 0.36,
      funding_z_24: -0.46,
    },
  },
  {
    symbol: "LINKUSDT",
    baseScore: 0.312,
    regime: "low_vol",
    clusterShap: {
      "Trend/Momentum": -0.48,
      "Volatility/Range": 0.12,
      "Volume/Liquidity": -0.29,
      "Carry/Funding": -0.14,
    },
    baselineFeatures: {
      ema_spread_8_24: -0.014,
      ret_4: -0.018,
      rvol_12: 0.009,
      vol_z_24: -0.75,
      funding_z_24: 0.3,
    },
    sensitivities: {
      ema_spread_8_24: 46.0,
      ret_4: 22.0,
      rvol_12: -32.0,
      vol_z_24: 0.39,
      funding_z_24: -0.5,
    },
  },
  {
    symbol: "ARBUSDT",
    baseScore: 0.196,
    regime: "low_vol",
    clusterShap: {
      "Trend/Momentum": -0.72,
      "Volatility/Range": -0.15,
      "Volume/Liquidity": -0.36,
      "Carry/Funding": -0.21,
    },
    baselineFeatures: {
      ema_spread_8_24: -0.021,
      ret_4: -0.026,
      rvol_12: 0.011,
      vol_z_24: -1.1,
      funding_z_24: 0.85,
    },
    sensitivities: {
      ema_spread_8_24: 45.0,
      ret_4: 24.0,
      rvol_12: -34.0,
      vol_z_24: 0.37,
      funding_z_24: -0.48,
    },
  },
];

export const DEFAULT_SYMBOLS = SAMPLE_ASSETS.map((a) => a.symbol);

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function logit(p: number): number {
  const clamped = Math.min(0.9999, Math.max(0.0001, p));
  return Math.log(clamped / (1 - clamped));
}

function clamp(val: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, val));
}

export function getBaselineFeatures(symbol: string): Record<string, number> {
  const found = SAMPLE_ASSETS.find((a) => a.symbol === symbol);
  if (found) {
    return { ...found.baselineFeatures };
  }
  return Object.fromEntries(
    WHAT_IF_FEATURES.map((f) => [f.name, Number(((f.p05 + f.p95) / 2).toFixed(4))])
  );
}

function computeFlipThresholds(
  asset: SampleAssetProfile,
  threshold: number
): Record<string, number> {
  const targetLogit = logit(threshold);
  const baseLogit = logit(asset.baseScore);
  const neededDelta = targetLogit - baseLogit;
  const flips: Record<string, number> = {};

  for (const spec of WHAT_IF_FEATURES) {
    const sens = asset.sensitivities[spec.name] ?? 0;
    if (Math.abs(sens) < 1e-9) continue;
    const baseVal = asset.baselineFeatures[spec.name] ?? 0;
    const candidate = baseVal + neededDelta / sens;
    if (candidate >= spec.p05 && candidate <= spec.p95) {
      flips[spec.name] = Number(candidate.toFixed(4));
    }
  }
  return flips;
}

export function buildOfflineScanResponse(
  asOfTime: string,
  threshold: number
): ScanResponse {
  const results: ScanItem[] = SAMPLE_ASSETS.map((asset) => {
    const passed = asset.baseScore >= threshold;
    return {
      symbol: asset.symbol,
      calibrated_score: asset.baseScore,
      passed_funnel: passed,
      regime: asset.regime,
      cluster_shap: { ...asset.clusterShap },
      what_if_thresholds: computeFlipThresholds(asset, threshold),
    };
  }).sort((a, b) => b.calibrated_score - a.calibrated_score);

  const passedCount = results.filter((r) => r.passed_funnel).length;

  return {
    as_of_time: asOfTime,
    certificate_sha256: APPROVED_CERTIFICATE.certificate_sha256,
    model_status: "APPROVED",
    passed_count: passedCount,
    filtered_count: results.length - passedCount,
    results,
  };
}

export function runOfflineWhatIf(
  symbol: string,
  asOfTime: string,
  overrides: Record<string, number>,
  threshold: number
): WhatIfResult {
  const asset =
    SAMPLE_ASSETS.find((a) => a.symbol === symbol) ?? SAMPLE_ASSETS[0];

  const clampedOverrides: Record<string, number> = {};
  const wasClamped: Record<string, boolean> = {};
  const newClusterShap: Record<string, number> = { ...asset.clusterShap };

  let logitDelta = 0;

  for (const [featName, rawVal] of Object.entries(overrides)) {
    const spec = WHAT_IF_FEATURES.find((f) => f.name === featName);
    if (!spec) continue;
    const clampedVal = clamp(rawVal, spec.p05, spec.p95);
    clampedOverrides[featName] = Number(clampedVal.toFixed(4));
    wasClamped[featName] = Math.abs(clampedVal - rawVal) > 1e-9;

    const baseVal = asset.baselineFeatures[featName] ?? 0;
    const sens = asset.sensitivities[featName] ?? 0;
    const contrib = (clampedVal - baseVal) * sens;
    logitDelta += contrib;
    newClusterShap[spec.cluster] = Number(
      ((newClusterShap[spec.cluster] ?? 0) + contrib * 0.65).toFixed(4)
    );
  }

  const newScore = Number(
    clamp(sigmoid(logit(asset.baseScore) + logitDelta), 0.001, 0.999).toFixed(4)
  );
  const basePassed = asset.baseScore >= threshold;
  const newPassed = newScore >= threshold;

  return {
    symbol: asset.symbol,
    as_of_time: asOfTime,
    certificate_sha256: APPROVED_CERTIFICATE.certificate_sha256,
    threshold,
    regime: asset.regime,
    base_score: asset.baseScore,
    new_score: newScore,
    score_delta: Number((newScore - asset.baseScore).toFixed(4)),
    base_passed_funnel: basePassed,
    new_passed_funnel: newPassed,
    decision_flipped: basePassed !== newPassed,
    original_overrides: overrides,
    clamped_overrides: clampedOverrides,
    was_clamped: wasClamped,
    base_cluster_shap: { ...asset.clusterShap },
    new_cluster_shap: newClusterShap,
    flip_thresholds: computeFlipThresholds(asset, threshold),
  };
}
