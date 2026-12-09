"""Multi-consist parity evaluation and tracemalloc linear scaling probe."""

import random
import time
import tracemalloc
from typing import Sequence

from ..axle_step_clipper.contracts import AxleStepConfig
from ..axle_step_clipper.service import (
    apply_accumulated_gradient,
    create_initial_model_state,
)
from ..bearing_heat_sum.contracts import ThermalGradientAccumulator
from ..bearing_heat_sum.service import (
    compute_shard_thermal_delta,
    create_empty_accumulator,
    fold_shard_delta,
    merge_accumulators,
)
from ..bogie_pad_zeroer.contracts import BaselineRuleSnapshot
from ..bogie_pad_zeroer.service import (
    compute_thermal_moments,
    merge_thermal_moments,
    project_consist_features,
)
from ..consist_axle_feed.contracts import AxleTelemetrySample, ConsistIntakePolicy
from ..consist_axle_feed.service import (
    evaluate_probe_mask,
    ingest_consist_batch,
    partition_into_micro_batches,
    slice_by_trainset_shard,
)
from .contracts import BenchProbeReport, ParityProbeReport, TopologyOutcome


def generate_synthetic_consist_samples(
    num_items: int,
    seed: int = 42,
    include_masked: bool = True,
    rule_epoch: int = 1,
) -> tuple[AxleTelemetrySample, ...]:
    """Generate deterministic CR400-style EMU consist axle-box sensor samples."""
    rng = random.Random(seed)
    trainsets = ("CR400AF-2001", "CR400BF-5032", "CR400AF-2088")
    channels = ("IR", "PT100")
    brakes = ("RELEASED", "DYNAMIC", "FRICTION")
    rows: list[AxleTelemetrySample] = []

    for idx in range(num_items):
        trainset = trainsets[idx % len(trainsets)]
        slot = (idx // 32) % 2
        car_no = (idx % 8) + 1
        bogie_pos = (idx // 8) % 2
        axle_idx = (idx // 16) % 2
        ambient = 18.0 + (idx % 7) * 0.8
        speed = 260.0 + rng.uniform(-35.0, 50.0)
        load_kn = 155.0 + rng.uniform(-12.0, 18.0)
        brake = brakes[idx % len(brakes)]
        channel = channels[idx % 2]
        true_rise = 14.0 + 0.03 * (speed - 250.0) + (2.4 if brake == "FRICTION" else 0.4)
        axle_temp = ambient + true_rise + rng.uniform(-1.2, 1.8)

        is_coupled = True
        is_padded = False
        probe_status = "OK"
        if include_masked and idx % 11 == 5:
            is_padded = True
            probe_status = "PADDING"
            axle_temp = -999.0
        elif include_masked and idx % 13 == 9:
            is_coupled = False
            axle_temp = 120.0
        elif include_masked and idx % 17 == 12:
            probe_status = "OPEN_CIRCUIT"
            axle_temp = 999.9

        rows.append(
            AxleTelemetrySample(
                reading_id=f"RD-{idx:06d}",
                trainset_id=trainset,
                consist_slot=slot,
                car_no=car_no,
                bogie_pos=bogie_pos,
                axle_idx=axle_idx,
                probe_channel=channel,
                axle_temp_c=axle_temp,
                ambient_c=ambient,
                speed_kmh=speed,
                axle_load_kn=load_kn,
                brake_state=brake,
                station_seq=10 + (idx % 40),
                timestamp_s=1_700_000_000 + idx * 2,
                target_rise_c=true_rise,
                is_coupled=is_coupled,
                is_padded=is_padded,
                probe_status=probe_status,
                rule_epoch=rule_epoch,
            )
        )
    return tuple(rows)


def _evaluate_chunked_topology(
    name: str,
    batches: Sequence,
    rule: BaselineRuleSnapshot,
    step_config: AxleStepConfig,
) -> TopologyOutcome:
    local_moments = [compute_thermal_moments(b.frames, rule) for b in batches]
    global_moment = merge_thermal_moments(local_moments, scale_floor=rule.scale_floor)

    model = create_initial_model_state(
        rule_epoch=rule.rule_epoch,
        feature_dim=4,
        initial_weights=(0.35, 0.2, 0.15, 0.05),
        initial_bias=1.2,
    )
    shard_accs: list[ThermalGradientAccumulator] = []
    for sub in batches:
        mat = project_consist_features(sub, rule, shared_moment=global_moment)
        delta = compute_shard_thermal_delta(mat, model.weights, model.bias)
        sub_acc = create_empty_accumulator(rule_epoch=rule.rule_epoch, feature_dim=4)
        shard_accs.append(fold_shard_delta(sub_acc, delta))

    merged_acc = merge_accumulators(shard_accs)
    next_model, _ = apply_accumulated_gradient(model, merged_acc, step_config)
    return TopologyOutcome(
        topology_name=name,
        active_count=merged_acc.active_count,
        masked_count=merged_acc.masked_count,
        grad_ticks=merged_acc.grad_ticks,
        weights=next_model.weights,
        bias=next_model.bias,
    )


def verify_topology_parity(
    samples: Sequence[AxleTelemetrySample],
    policy: ConsistIntakePolicy,
    rule: BaselineRuleSnapshot,
    step_config: AxleStepConfig,
    seed: int = 7,
) -> ParityProbeReport:
    """Verify exact numerical parity across 5 batching topologies and padded masking."""
    full_batch = ingest_consist_batch("full", samples, policy)
    single_batches = partition_into_micro_batches(full_batch, 1)
    micro_batches = partition_into_micro_batches(full_batch, 3)

    rng = random.Random(seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)
    shuffled_batch = ingest_consist_batch("shuffled", shuffled, policy)
    sharded_batches = slice_by_trainset_shard(shuffled, policy)

    outcomes = (
        _evaluate_chunked_topology("single_item", single_batches, rule, step_config),
        _evaluate_chunked_topology("micro_batch_3", micro_batches, rule, step_config),
        _evaluate_chunked_topology("full_batch", (full_batch,), rule, step_config),
        _evaluate_chunked_topology("shuffled_full", (shuffled_batch,), rule, step_config),
        _evaluate_chunked_topology("multi_shard", sharded_batches, rule, step_config),
    )

    ref = outcomes[0]
    max_w_diff = 0.0
    max_b_diff = 0.0
    max_g_diff = 0.0
    for out in outcomes[1:]:
        w_diff = max(abs(a - b) for a, b in zip(ref.weights, out.weights))
        b_diff = abs(ref.bias - out.bias)
        g_diff = max(abs(a - b) for a, b in zip(ref.grad_ticks, out.grad_ticks)) / 1e12
        max_w_diff = max(max_w_diff, w_diff)
        max_b_diff = max(max_b_diff, b_diff)
        max_g_diff = max(max_g_diff, g_diff)

    # Compare active-only subset against active + extra uncoupled/padded slots.
    active_only = [
        s
        for s in samples
        if s.timestamp_s <= policy.cutoff_ts
        and s.station_seq <= policy.cutoff_station_seq
        and s.rule_epoch == policy.active_rule_epoch
        and evaluate_probe_mask(s, policy)[0]
    ]
    active_batch = ingest_consist_batch("unpadded", active_only, policy)
    unpadded_out = _evaluate_chunked_topology("unpadded", (active_batch,), rule, step_config)
    padded_diff = max(
        max(abs(a - b) for a, b in zip(ref.weights, unpadded_out.weights)),
        abs(ref.bias - unpadded_out.bias),
    )

    all_ok = (
        max_w_diff <= 1e-12
        and max_b_diff <= 1e-12
        and max_g_diff <= 1e-12
        and padded_diff <= 1e-12
    )
    return ParityProbeReport(
        active_count=ref.active_count,
        masked_count=ref.masked_count,
        max_weight_diff=max_w_diff,
        max_bias_diff=max_b_diff,
        max_grad_diff=max_g_diff,
        padded_max_diff=padded_diff,
        all_equivalent=all_ok,
        outcomes=outcomes,
    )


def run_memory_and_latency_bench(
    num_items: int = 400,
    batch_size: int = 32,
) -> BenchProbeReport:
    """Measure streaming O(N) throughput, P95 latency, and tracemalloc peak memory."""
    if num_items <= 0 or batch_size <= 0:
        raise ValueError("num_items and batch_size must be positive")
    samples = generate_synthetic_consist_samples(num_items, seed=19, include_masked=True)
    rule = BaselineRuleSnapshot(rule_epoch=1)
    policy = ConsistIntakePolicy(
        cutoff_ts=2_000_000_000,
        cutoff_station_seq=500,
        active_rule_epoch=1,
    )
    step_cfg = AxleStepConfig()
    model = create_initial_model_state(rule_epoch=1, feature_dim=4)
    acc = create_empty_accumulator(rule_epoch=1, feature_dim=4)

    latencies_ms: list[float] = []
    tracemalloc.start()
    t_start = time.perf_counter()
    try:
        for idx in range(0, len(samples), batch_size):
            b0 = time.perf_counter()
            chunk = samples[idx : idx + batch_size]
            batch = ingest_consist_batch(f"bench-{idx}", chunk, policy)
            mat = project_consist_features(batch, rule)
            delta = compute_shard_thermal_delta(mat, model.weights, model.bias)
            acc = fold_shard_delta(acc, delta)
            model, _ = apply_accumulated_gradient(model, acc, step_cfg)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    latencies_ms.sort()
    p95_idx = min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))
    return BenchProbeReport(
        num_items=num_items,
        batch_size=batch_size,
        elapsed_ms=round(elapsed_ms, 3),
        items_per_sec=round(num_items / max(elapsed_ms / 1000.0, 1e-9), 2),
        p95_batch_ms=round(latencies_ms[p95_idx], 4),
        peak_memory_kib=round(peak_bytes / 1024.0, 2),
        peak_bytes_per_item=round(peak_bytes / num_items, 2),
        active_processed=acc.active_count,
        masked_skipped=acc.masked_count,
    )
