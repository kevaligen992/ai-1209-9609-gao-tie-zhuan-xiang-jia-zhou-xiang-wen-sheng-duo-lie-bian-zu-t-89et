"""Sun-glint IR spike damping, extreme-excursion stability, and epoch fencing."""

import math
from typing import Iterable

from ..bearing_heat_sum.contracts import FIXED_TICK_SCALE, ShardThermalDelta
from ..bogie_pad_zeroer.contracts import NormalizedConsistMatrix
from .contracts import GateBatchSummary, GateEvaluation, SpikeGatePolicy


def _bounded_sigmoid_decay(excess: float, scale: float) -> float:
    """Evaluate 1 / (1 + exp(excess / scale)) safely for arbitrarily large inputs."""
    if not math.isfinite(excess):
        return 0.0
    if excess <= 0.0:
        return 1.0
    ratio = excess / max(scale, 1e-9)
    if ratio >= 700.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(ratio))


def compute_bounded_spike_damping(
    excursions: Iterable[float],
    policy: SpikeGatePolicy,
) -> tuple[float, float, int]:
    """Compute bounded damping factor in [damping_floor, 1.0] from active excursions."""
    vals = [abs(v) for v in excursions if math.isfinite(v)]
    if not vals:
        return 1.0, 0.0, 0

    max_exc = max(vals)
    spike_count = sum(1 for v in vals if v > policy.spike_threshold)
    if spike_count == 0:
        return 1.0, max_exc, 0

    # Smoothly damp extreme sun-glint spikes while retaining long-tail warm-journal signal.
    excess = max_exc - policy.spike_threshold
    decay = _bounded_sigmoid_decay(excess, policy.excursion_scale)
    floor = max(0.0, min(1.0, policy.damping_floor))
    damping = floor + (1.0 - floor) * decay
    return damping, max_exc, spike_count


def evaluate_shard_gate(
    matrix: NormalizedConsistMatrix,
    policy: SpikeGatePolicy,
) -> GateEvaluation:
    """Screen a consist matrix against epoch, causal window, and sun-glint fences."""
    if matrix.rule_epoch != policy.active_rule_epoch:
        return GateEvaluation(
            shard_id=matrix.shard_id,
            rule_epoch=matrix.rule_epoch,
            accepted=False,
            quarantined=True,
            reason="stale_rule_epoch",
            damping_factor=0.0,
            max_excursion_ratio=0.0,
            spike_count=0,
        )

    if (
        matrix.max_timestamp_s > policy.cutoff_ts
        or matrix.max_station_seq > policy.cutoff_station_seq
    ):
        return GateEvaluation(
            shard_id=matrix.shard_id,
            rule_epoch=matrix.rule_epoch,
            accepted=False,
            quarantined=True,
            reason="future_window_leakage",
            damping_factor=0.0,
            max_excursion_ratio=0.0,
            spike_count=0,
        )

    if matrix.active_count == 0:
        return GateEvaluation(
            shard_id=matrix.shard_id,
            rule_epoch=matrix.rule_epoch,
            accepted=True,
            quarantined=False,
            reason="empty_active_shard",
            damping_factor=1.0,
            max_excursion_ratio=0.0,
            spike_count=0,
        )

    excursions: list[float] = []
    mean_d = matrix.moment_state.mean_delta_c
    denom = max(matrix.moment_state.std_delta_c, 1.0)
    for row in matrix.rows:
        if not row.active:
            continue
        ratio = abs(row.raw_delta_c - mean_d) / denom
        excursions.append(max(abs(row.z_delta_c), ratio))

    damping, max_exc, spike_count = compute_bounded_spike_damping(excursions, policy)
    reason = "glint_damped" if spike_count > 0 else "clean_pass"
    return GateEvaluation(
        shard_id=matrix.shard_id,
        rule_epoch=matrix.rule_epoch,
        accepted=True,
        quarantined=False,
        reason=reason,
        damping_factor=damping,
        max_excursion_ratio=max_exc,
        spike_count=spike_count,
    )


def scale_delta_by_gate(
    delta: ShardThermalDelta,
    gate: GateEvaluation,
) -> ShardThermalDelta:
    """Apply gate damping or quarantine zeroing to a ShardThermalDelta."""
    if delta.rule_epoch != gate.rule_epoch:
        raise ValueError(
            f"Gate epoch {gate.rule_epoch} does not match delta epoch {delta.rule_epoch}"
        )
    if not gate.accepted or gate.damping_factor <= 0.0:
        return ShardThermalDelta(
            shard_id=delta.shard_id,
            rule_epoch=delta.rule_epoch,
            feature_dim=delta.feature_dim,
            active_count=0,
            masked_count=delta.active_count + delta.masked_count,
            grad_ticks=tuple(0 for _ in delta.grad_ticks),
            bias_grad_tick=0,
            sq_err_tick=0,
            max_timestamp_s=delta.max_timestamp_s,
            max_station_seq=delta.max_station_seq,
            damping_applied=0.0,
        )
    if abs(gate.damping_factor - 1.0) <= 1e-12:
        return delta

    scale = gate.damping_factor
    scaled_ticks = tuple(int(round(t * scale)) for t in delta.grad_ticks)
    scaled_bias = int(round(delta.bias_grad_tick * scale))
    scaled_sq = int(round(delta.sq_err_tick * scale * scale))
    # Keep sq_err_tick bounded inside fixed tick representation.
    scaled_sq = max(0, min(scaled_sq, max(delta.sq_err_tick, FIXED_TICK_SCALE * 1_000_000)))
    return ShardThermalDelta(
        shard_id=delta.shard_id,
        rule_epoch=delta.rule_epoch,
        feature_dim=delta.feature_dim,
        active_count=delta.active_count,
        masked_count=delta.masked_count,
        grad_ticks=scaled_ticks,
        bias_grad_tick=scaled_bias,
        sq_err_tick=scaled_sq,
        max_timestamp_s=delta.max_timestamp_s,
        max_station_seq=delta.max_station_seq,
        damping_applied=scale,
    )


def filter_stale_epoch_deltas(
    deltas: Iterable[ShardThermalDelta],
    active_rule_epoch: int,
) -> tuple[tuple[ShardThermalDelta, ...], tuple[ShardThermalDelta, ...]]:
    """Partition shard deltas into active-epoch accepted and stale-epoch quarantined."""
    accepted: list[ShardThermalDelta] = []
    quarantined: list[ShardThermalDelta] = []
    for delta in deltas:
        if delta.rule_epoch == active_rule_epoch:
            accepted.append(delta)
        else:
            quarantined.append(delta)
    return tuple(accepted), tuple(quarantined)


def summarize_gate_evaluations(
    evaluations: Iterable[GateEvaluation],
) -> GateBatchSummary:
    """Aggregate shard-level spike gate decisions into a diagnostic summary."""
    eval_list = list(evaluations)
    if not eval_list:
        return GateBatchSummary(
            total_shards=0,
            accepted_shards=0,
            quarantined_shards=0,
            damped_shards=0,
            min_damping_factor=1.0,
            max_excursion_ratio=0.0,
            total_spikes=0,
        )
    accepted_cnt = sum(1 for item in eval_list if item.accepted)
    quar_cnt = sum(1 for item in eval_list if item.quarantined)
    damped_cnt = sum(1 for item in eval_list if item.is_damped)
    min_damp = min(item.damping_factor for item in eval_list)
    max_exc = max(item.max_excursion_ratio for item in eval_list)
    total_spikes = sum(item.spike_count for item in eval_list)
    return GateBatchSummary(
        total_shards=len(eval_list),
        accepted_shards=accepted_cnt,
        quarantined_shards=quar_cnt,
        damped_shards=damped_cnt,
        min_damping_factor=min_damp,
        max_excursion_ratio=max_exc,
        total_spikes=total_spikes,
    )
