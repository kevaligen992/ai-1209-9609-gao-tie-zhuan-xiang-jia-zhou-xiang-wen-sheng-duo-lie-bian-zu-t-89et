"""Public contracts for deterministic fixed-tick thermal gradient reduction."""

from dataclasses import dataclass

FIXED_TICK_SCALE = 1_000_000_000_000  # 1e-12 C-grad unit resolution


@dataclass(frozen=True, slots=True)
class ShardThermalDelta:
    """Order-invariant gradient delta emitted by a single consist shard."""

    shard_id: str
    rule_epoch: int
    feature_dim: int
    active_count: int
    masked_count: int
    grad_ticks: tuple[int, ...]
    bias_grad_tick: int
    sq_err_tick: int
    max_timestamp_s: int
    max_station_seq: int
    damping_applied: float = 1.0

    def as_float_grads(self) -> tuple[float, ...]:
        return tuple(tick / FIXED_TICK_SCALE for tick in self.grad_ticks)

    @property
    def bias_grad(self) -> float:
        return self.bias_grad_tick / FIXED_TICK_SCALE

    @property
    def sq_err_sum(self) -> float:
        return self.sq_err_tick / FIXED_TICK_SCALE


@dataclass(frozen=True, slots=True)
class ThermalGradientAccumulator:
    """Associative O(D)-memory accumulator tracking cross-consist gradient ticks."""

    rule_epoch: int
    feature_dim: int
    active_count: int
    masked_count: int
    grad_ticks: tuple[int, ...]
    bias_grad_tick: int
    sq_err_tick: int
    applied_shards: tuple[str, ...]

    def mean_gradients(self) -> tuple[float, ...]:
        if self.active_count <= 0:
            return tuple(0.0 for _ in self.grad_ticks)
        denom = self.active_count * FIXED_TICK_SCALE
        return tuple(tick / denom for tick in self.grad_ticks)

    @property
    def mean_bias_grad(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return self.bias_grad_tick / (self.active_count * FIXED_TICK_SCALE)

    @property
    def mean_sq_err(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return self.sq_err_tick / (self.active_count * FIXED_TICK_SCALE)
