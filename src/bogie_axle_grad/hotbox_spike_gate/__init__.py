"""Sun-glint IR spike gating, anomalous axle damping, and stale baseline fence."""

from .contracts import GateBatchSummary, GateEvaluation, SpikeGatePolicy
from .service import (
    compute_bounded_spike_damping,
    evaluate_shard_gate,
    filter_stale_epoch_deltas,
    scale_delta_by_gate,
    summarize_gate_evaluations,
)

__all__ = [
    "GateBatchSummary",
    "GateEvaluation",
    "SpikeGatePolicy",
    "compute_bounded_spike_damping",
    "evaluate_shard_gate",
    "filter_stale_epoch_deltas",
    "scale_delta_by_gate",
    "summarize_gate_evaluations",
]
