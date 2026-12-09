"""Public contracts for bogie ambient-delta scaling and masked zeroing."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BaselineRuleSnapshot:
    """Versioned thermal baseline rule parameters propagated across pipeline stages."""

    rule_epoch: int
    ambient_offset_c: float = 2.5
    temp_pivot_c: float = 42.0
    scale_floor: float = 1e-6
    alpha_gain: float = 1.25
    beta_clip: float = 25.0


@dataclass(frozen=True, slots=True)
class ThermalMomentState:
    """Order-invariant shifted central moment summary for active axle probes."""

    rule_epoch: int
    active_count: int
    pivot_c: float
    shifted_sum_c: float
    shifted_sq_sum_c2: float
    mean_delta_c: float
    variance_c2: float
    std_delta_c: float
    flat_temp_guarded: bool


@dataclass(frozen=True, slots=True)
class ZeroedFeatureRow:
    """Single axle-box feature row with strict zero-masking for inactive slots."""

    reading_id: str
    trainset_id: str
    sort_key: tuple[str, int, int, int, int, str, int, str]
    active: bool
    mask_weight: float
    raw_delta_c: float
    z_delta_c: float
    excursion_weight: float
    features: tuple[float, float, float, float]
    target_rise_c: float


@dataclass(frozen=True, slots=True)
class NormalizedConsistMatrix:
    """Projected consist feature batch aligned to a specific BaselineRuleSnapshot."""

    shard_id: str
    rule_epoch: int
    rows: tuple[ZeroedFeatureRow, ...]
    moment_state: ThermalMomentState
    active_count: int
    masked_count: int
    max_timestamp_s: int
    max_station_seq: int
