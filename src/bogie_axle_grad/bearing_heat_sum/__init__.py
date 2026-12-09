"""Cross-consist deterministic thermal gradient reduction and shard retraction."""

from .contracts import (
    FIXED_TICK_SCALE,
    ShardThermalDelta,
    ThermalGradientAccumulator,
)
from .service import (
    compute_shard_thermal_delta,
    create_empty_accumulator,
    fold_shard_delta,
    merge_accumulators,
    reduce_consist_matrices,
    retract_shard_delta,
    ticks_to_floats,
)

__all__ = [
    "FIXED_TICK_SCALE",
    "ShardThermalDelta",
    "ThermalGradientAccumulator",
    "compute_shard_thermal_delta",
    "create_empty_accumulator",
    "fold_shard_delta",
    "merge_accumulators",
    "reduce_consist_matrices",
    "retract_shard_delta",
    "ticks_to_floats",
]
