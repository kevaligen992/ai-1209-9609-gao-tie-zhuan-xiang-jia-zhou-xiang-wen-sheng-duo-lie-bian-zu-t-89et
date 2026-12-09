"""Public data contracts for EMU consist axle-box telemetry intake."""

from dataclasses import dataclass, field


VALID_CHANNELS = frozenset({"IR", "PT100"})
VALID_BRAKE_STATES = frozenset({"RELEASED", "DYNAMIC", "FRICTION"})
FAULT_PROBE_STATUSES = frozenset({"OFFLINE", "FAULT", "OPEN_CIRCUIT", "PADDING", "UNCALIBRATED"})


@dataclass(frozen=True, slots=True)
class AxleTelemetrySample:
    """Single wayside IR or onboard PT100 axle-box temperature reading."""

    reading_id: str
    trainset_id: str
    consist_slot: int
    car_no: int
    bogie_pos: int
    axle_idx: int
    probe_channel: str
    axle_temp_c: float
    ambient_c: float
    speed_kmh: float
    axle_load_kn: float
    brake_state: str
    station_seq: int
    timestamp_s: int
    target_rise_c: float = 0.0
    is_coupled: bool = True
    is_padded: bool = False
    probe_status: str = "OK"
    rule_epoch: int = 1


@dataclass(frozen=True, slots=True)
class ConsistIntakePolicy:
    """Boundaries governing causal station cutoff and physical sensor validity."""

    cutoff_ts: int
    cutoff_station_seq: int
    active_rule_epoch: int = 1
    min_temp_c: float = -60.0
    max_temp_c: float = 250.0
    sentinel_temps: tuple[float, ...] = (-999.0, -273.15, 999.9)
    max_speed_kmh: float = 420.0
    max_load_kn: float = 300.0


@dataclass(frozen=True, slots=True)
class MaskedAxleFrame:
    """Canonicalized sample annotated with strict zero-contribution mask metadata."""

    sample: AxleTelemetrySample
    sort_key: tuple[str, int, int, int, int, str, int, str]
    active: bool
    mask_weight: float
    mask_reason: str


@dataclass(frozen=True, slots=True)
class ConsistSliceBatch:
    """Validated consist batch partitioned into active/masked frames and quarantined rows."""

    shard_id: str
    rule_epoch: int
    frames: tuple[MaskedAxleFrame, ...]
    future_quarantined: tuple[AxleTelemetrySample, ...] = field(default_factory=tuple)
    epoch_mismatched: tuple[AxleTelemetrySample, ...] = field(default_factory=tuple)
    total_raw: int = 0
    active_count: int = 0
    masked_count: int = 0
    future_leaked_count: int = 0
    epoch_rejected_count: int = 0

    @property
    def max_timestamp_s(self) -> int:
        if not self.frames:
            return 0
        return max(frame.sample.timestamp_s for frame in self.frames)

    @property
    def max_station_seq(self) -> int:
        if not self.frames:
            return 0
        return max(frame.sample.station_seq for frame in self.frames)
