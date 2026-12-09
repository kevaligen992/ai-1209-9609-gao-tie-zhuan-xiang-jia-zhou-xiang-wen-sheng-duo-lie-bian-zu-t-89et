"""Public contracts for sun-glint spike gating and stale epoch fencing."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SpikeGatePolicy:
    """Fencing and sun-glint damping thresholds bound to an active rule epoch."""

    active_rule_epoch: int
    cutoff_ts: int
    cutoff_station_seq: int
    spike_threshold: float = 6.5
    damping_floor: float = 0.15
    excursion_scale: float = 1.5


@dataclass(frozen=True, slots=True)
class GateEvaluation:
    """Gate disposition for a consist shard prior to gradient reduction and commit."""

    shard_id: str
    rule_epoch: int
    accepted: bool
    quarantined: bool
    reason: str
    damping_factor: float
    max_excursion_ratio: float
    spike_count: int

    @property
    def is_damped(self) -> bool:
        return self.accepted and self.damping_factor < 1.0


@dataclass(frozen=True, slots=True)
class GateBatchSummary:
    """Aggregated screening diagnostics across multiple consist shards."""

    total_shards: int
    accepted_shards: int
    quarantined_shards: int
    damped_shards: int
    min_damping_factor: float
    max_excursion_ratio: float
    total_spikes: int
