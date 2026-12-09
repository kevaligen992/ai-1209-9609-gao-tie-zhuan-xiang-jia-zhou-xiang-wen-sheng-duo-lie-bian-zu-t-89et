"""Exact associative thermal gradient reduction across EMU consist shards."""

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
from typing import Iterable, Sequence

from ..bogie_pad_zeroer.contracts import NormalizedConsistMatrix
from .contracts import (
    FIXED_TICK_SCALE,
    ShardThermalDelta,
    ThermalGradientAccumulator,
)

_SCALE_DEC = Decimal(FIXED_TICK_SCALE)
_PREC = 36


def _to_tick(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite gradient component encountered: {value}")
    with localcontext() as ctx:
        ctx.prec = _PREC
        scaled = Decimal.from_float(value) * _SCALE_DEC
        return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def ticks_to_floats(ticks: Sequence[int]) -> tuple[float, ...]:
    """Convert fixed-point integer ticks back into Python floats."""
    return tuple(t / FIXED_TICK_SCALE for t in ticks)


def create_empty_accumulator(
    rule_epoch: int,
    feature_dim: int = 4,
) -> ThermalGradientAccumulator:
    """Create a zeroed O(D) thermal gradient accumulator for a rule epoch."""
    if feature_dim <= 0:
        raise ValueError("feature_dim must be positive")
    return ThermalGradientAccumulator(
        rule_epoch=rule_epoch,
        feature_dim=feature_dim,
        active_count=0,
        masked_count=0,
        grad_ticks=tuple(0 for _ in range(feature_dim)),
        bias_grad_tick=0,
        sq_err_tick=0,
        applied_shards=(),
    )


def compute_shard_thermal_delta(
    matrix: NormalizedConsistMatrix,
    weights: Sequence[float],
    bias: float,
    damping_scale: float = 1.0,
) -> ShardThermalDelta:
    """Reduce a normalized consist matrix into an order-invariant ShardThermalDelta."""
    dim = len(weights)
    if dim <= 0:
        raise ValueError("weights must be non-empty")
    if not math.isfinite(bias) or not math.isfinite(damping_scale):
        raise ValueError("bias and damping_scale must be finite")
    if damping_scale < 0.0:
        raise ValueError("damping_scale must be non-negative")

    grad_ticks = [0] * dim
    bias_tick = 0
    sq_err_tick = 0
    active_seen = 0
    masked_seen = 0

    for row in matrix.rows:
        if not row.active or row.mask_weight <= 0.0:
            masked_seen += 1
            continue
        if len(row.features) != dim:
            raise ValueError(
                f"Feature dimension mismatch: expected {dim}, got {len(row.features)}"
            )
        active_seen += 1
        pred = bias
        for j in range(dim):
            pred += weights[j] * row.features[j]
        err = pred - row.target_rise_c
        # Clamp per-axle residual gradient contribution to avoid overflow prior to tick encoding.
        bounded_err = max(-1e6, min(1e6, err)) * row.mask_weight * damping_scale
        for j in range(dim):
            grad_ticks[j] += _to_tick(bounded_err * row.features[j])
        bias_tick += _to_tick(bounded_err)
        sq_err_tick += _to_tick(0.5 * bounded_err * bounded_err)

    return ShardThermalDelta(
        shard_id=matrix.shard_id,
        rule_epoch=matrix.rule_epoch,
        feature_dim=dim,
        active_count=active_seen,
        masked_count=masked_seen,
        grad_ticks=tuple(grad_ticks),
        bias_grad_tick=bias_tick,
        sq_err_tick=sq_err_tick,
        max_timestamp_s=matrix.max_timestamp_s,
        max_station_seq=matrix.max_station_seq,
        damping_applied=damping_scale,
    )


def fold_shard_delta(
    acc: ThermalGradientAccumulator,
    delta: ShardThermalDelta,
) -> ThermalGradientAccumulator:
    """Fold a single ShardThermalDelta into the accumulator under strict epoch check."""
    if delta.rule_epoch != acc.rule_epoch:
        raise ValueError(
            f"Epoch mismatch folding shard {delta.shard_id}: {delta.rule_epoch} != {acc.rule_epoch}"
        )
    if delta.feature_dim != acc.feature_dim:
        raise ValueError(
            f"Dimension mismatch folding shard {delta.shard_id}: {delta.feature_dim} != {acc.feature_dim}"
        )
    merged_ticks = tuple(
        a + b for a, b in zip(acc.grad_ticks, delta.grad_ticks)
    )
    shards = tuple(sorted(set(acc.applied_shards) | {delta.shard_id}))
    return ThermalGradientAccumulator(
        rule_epoch=acc.rule_epoch,
        feature_dim=acc.feature_dim,
        active_count=acc.active_count + delta.active_count,
        masked_count=acc.masked_count + delta.masked_count,
        grad_ticks=merged_ticks,
        bias_grad_tick=acc.bias_grad_tick + delta.bias_grad_tick,
        sq_err_tick=acc.sq_err_tick + delta.sq_err_tick,
        applied_shards=shards,
    )


def retract_shard_delta(
    acc: ThermalGradientAccumulator,
    delta: ShardThermalDelta,
) -> ThermalGradientAccumulator:
    """Retract a previously folded shard delta atomically if epoch and membership match."""
    if delta.rule_epoch != acc.rule_epoch:
        raise ValueError(
            f"Cannot retract shard {delta.shard_id} across epoch boundary: "
            f"{delta.rule_epoch} != {acc.rule_epoch}"
        )
    if delta.shard_id not in acc.applied_shards:
        raise KeyError(f"Shard {delta.shard_id} is not present in accumulator")
    new_active = acc.active_count - delta.active_count
    new_masked = acc.masked_count - delta.masked_count
    if new_active < 0 or new_masked < 0:
        raise ValueError("Retraction would produce negative sample count")
    reduced_ticks = tuple(
        a - b for a, b in zip(acc.grad_ticks, delta.grad_ticks)
    )
    shards = tuple(s for s in acc.applied_shards if s != delta.shard_id)
    return ThermalGradientAccumulator(
        rule_epoch=acc.rule_epoch,
        feature_dim=acc.feature_dim,
        active_count=new_active,
        masked_count=new_masked,
        grad_ticks=reduced_ticks,
        bias_grad_tick=acc.bias_grad_tick - delta.bias_grad_tick,
        sq_err_tick=max(0, acc.sq_err_tick - delta.sq_err_tick),
        applied_shards=shards,
    )


def merge_accumulators(
    accumulators: Sequence[ThermalGradientAccumulator],
) -> ThermalGradientAccumulator:
    """Associatively combine multiple shard accumulators from the same rule epoch."""
    if not accumulators:
        raise ValueError("accumulators must be non-empty")
    first = accumulators[0]
    ticks = list(first.grad_ticks)
    active = first.active_count
    masked = first.masked_count
    bias_tick = first.bias_grad_tick
    sq_err = first.sq_err_tick
    shards = set(first.applied_shards)

    for other in accumulators[1:]:
        if other.rule_epoch != first.rule_epoch:
            raise ValueError(
                f"Cannot merge accumulators across epochs: {other.rule_epoch} != {first.rule_epoch}"
            )
        if other.feature_dim != first.feature_dim:
            raise ValueError("Accumulator feature_dim mismatch")
        for idx in range(first.feature_dim):
            ticks[idx] += other.grad_ticks[idx]
        active += other.active_count
        masked += other.masked_count
        bias_tick += other.bias_grad_tick
        sq_err += other.sq_err_tick
        shards.update(other.applied_shards)

    return ThermalGradientAccumulator(
        rule_epoch=first.rule_epoch,
        feature_dim=first.feature_dim,
        active_count=active,
        masked_count=masked,
        grad_ticks=tuple(ticks),
        bias_grad_tick=bias_tick,
        sq_err_tick=sq_err,
        applied_shards=tuple(sorted(shards)),
    )


def reduce_consist_matrices(
    matrices: Iterable[NormalizedConsistMatrix],
    weights: Sequence[float],
    bias: float,
    rule_epoch: int,
    damping_scale: float = 1.0,
) -> ThermalGradientAccumulator:
    """Fold a stream of normalized consist matrices directly into an accumulator."""
    acc = create_empty_accumulator(rule_epoch=rule_epoch, feature_dim=len(weights))
    for matrix in matrices:
        delta = compute_shard_thermal_delta(
            matrix=matrix,
            weights=weights,
            bias=bias,
            damping_scale=damping_scale,
        )
        acc = fold_shard_delta(acc, delta)
    return acc
