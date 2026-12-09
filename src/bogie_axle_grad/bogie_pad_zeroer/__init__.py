"""Ambient-delta feature projection, missing-probe zeroing, and flat-temp guards."""

from .contracts import (
    BaselineRuleSnapshot,
    NormalizedConsistMatrix,
    ThermalMomentState,
    ZeroedFeatureRow,
)
from .service import (
    compute_bounded_excursion_weights,
    compute_thermal_moments,
    merge_thermal_moments,
    project_consist_features,
)

__all__ = [
    "BaselineRuleSnapshot",
    "NormalizedConsistMatrix",
    "ThermalMomentState",
    "ZeroedFeatureRow",
    "compute_bounded_excursion_weights",
    "compute_thermal_moments",
    "merge_thermal_moments",
    "project_consist_features",
]
