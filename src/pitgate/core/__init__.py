"""PitGate Core: strictly causal features, 3-state regime, Triple-Barrier labeling, and sandboxes."""

from pitgate.core.features import (
    ECONOMIC_CLUSTERS,
    FEATURE_CLUSTERS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
    REGIME_STATES,
    compute_features,
    get_feature_schema,
    get_feature_schema_sha256,
)
from pitgate.core.labeling import (
    DEFAULT_COST_BPS,
    generate_planted_edge_dataset,
    generate_redteam_leaky_dataset,
    generate_redteam_noise_dataset,
    triple_barrier_label,
)

__all__ = [
    "DEFAULT_COST_BPS",
    "ECONOMIC_CLUSTERS",
    "FEATURE_CLUSTERS",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_SHA256",
    "REGIME_STATES",
    "compute_features",
    "generate_planted_edge_dataset",
    "generate_redteam_leaky_dataset",
    "generate_redteam_noise_dataset",
    "get_feature_schema",
    "get_feature_schema_sha256",
    "triple_barrier_label",
]
