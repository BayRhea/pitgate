export type CertificateStatus = "APPROVED" | "REJECTED";

export type EconomicCluster =
  | "Trend/Momentum"
  | "Volatility/Range"
  | "Volume/Liquidity"
  | "Carry/Funding";

export const ECONOMIC_CLUSTERS: readonly EconomicCluster[] = [
  "Trend/Momentum",
  "Volatility/Range",
  "Volume/Liquidity",
  "Carry/Funding",
] as const;

export type RegimeState = "low_vol" | "normal" | "high_vol" | string;

export interface FirewallMetrics {
  pbo: number;
  dsr: number;
  bss: number;
  ece: number;
  spiegelhalter_z: number;
  purge_ratio: number;
  avg_uniqueness: number;
  holdout_sharpe: number;
  holdout_auc: number;
}

export interface AuditCertificate {
  certificate_version: string;
  status: CertificateStatus;
  model_id: string;
  feature_schema_sha256: string;
  policy_sha256: string;
  artifact_sha256: string;
  metrics: FirewallMetrics;
  reasons: string[];
  issued_at_utc: string;
  certificate_sha256: string;
}

export interface ScanRequest {
  symbols: string[];
  as_of_time: string;
  threshold: number;
  include_shap: boolean;
  include_what_if: boolean;
}

export interface ScanItem {
  symbol: string;
  calibrated_score: number;
  passed_funnel: boolean;
  regime: RegimeState;
  cluster_shap: Record<string, number>;
  what_if_thresholds: Record<string, number>;
}

export interface ScanResponse {
  as_of_time: string;
  certificate_sha256: string;
  model_status: "APPROVED";
  passed_count: number;
  filtered_count: number;
  results: ScanItem[];
}

export interface WhatIfRequest {
  symbol: string;
  as_of_time: string;
  overrides: Record<string, number>;
  threshold: number;
}

export interface WhatIfResult {
  symbol: string;
  as_of_time: string;
  certificate_sha256: string;
  threshold: number;
  regime: RegimeState;
  base_score: number;
  new_score: number;
  score_delta: number;
  base_passed_funnel: boolean;
  new_passed_funnel: boolean;
  decision_flipped: boolean;
  original_overrides: Record<string, number>;
  clamped_overrides: Record<string, number>;
  was_clamped: Record<string, boolean>;
  base_cluster_shap: Record<string, number>;
  new_cluster_shap: Record<string, number>;
  flip_thresholds: Record<string, number>;
}

export interface FeatureSpec {
  name: string;
  label: string;
  cluster: EconomicCluster;
  p05: number;
  p95: number;
  step: number;
  unit: string;
}

export interface RedTeamScenario {
  id: string;
  label: string;
  category: string;
  certificate: AuditCertificate;
}

export type OperatingMode = "offline" | "live";
