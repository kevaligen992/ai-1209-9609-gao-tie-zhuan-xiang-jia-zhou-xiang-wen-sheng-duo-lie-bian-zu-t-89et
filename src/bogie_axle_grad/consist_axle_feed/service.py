"""Trainset consist intake, canonical sorting, masking, and window slicing."""

import math
from typing import Iterable

from .contracts import (
    VALID_BRAKE_STATES,
    VALID_CHANNELS,
    FAULT_PROBE_STATUSES,
    AxleTelemetrySample,
    ConsistIntakePolicy,
    ConsistSliceBatch,
    MaskedAxleFrame,
)


def canonical_sample_key(
    sample: AxleTelemetrySample,
) -> tuple[str, int, int, int, int, str, int, str]:
    """Return a deterministic composite sort key for order-invariant intake."""
    return (
        sample.trainset_id,
        sample.consist_slot,
        sample.car_no,
        sample.bogie_pos,
        sample.axle_idx,
        sample.probe_channel,
        sample.timestamp_s,
        sample.reading_id,
    )


def _is_finite_physical(value: float, low: float, high: float) -> bool:
    return math.isfinite(value) and low <= value <= high


def _matches_sentinel(value: float, sentinels: tuple[float, ...]) -> bool:
    for sentinel in sentinels:
        if abs(value - sentinel) <= 1e-6:
            return True
    return False


def evaluate_probe_mask(
    sample: AxleTelemetrySample,
    policy: ConsistIntakePolicy,
) -> tuple[bool, float, str]:
    """Determine whether an axle reading contributes or must be zero-masked."""
    if sample.is_padded:
        return False, 0.0, "padded_slot"
    if not sample.is_coupled:
        return False, 0.0, "uncoupled_car"
    status_upper = sample.probe_status.upper()
    if status_upper in FAULT_PROBE_STATUSES or status_upper != "OK":
        return False, 0.0, f"probe_status:{status_upper}"
    if sample.probe_channel not in VALID_CHANNELS:
        return False, 0.0, "invalid_channel"
    if sample.brake_state not in VALID_BRAKE_STATES:
        return False, 0.0, "invalid_brake_state"
    if not math.isfinite(sample.axle_temp_c) or _matches_sentinel(
        sample.axle_temp_c, policy.sentinel_temps
    ):
        return False, 0.0, "sentinel_axle_temp"
    if not _is_finite_physical(sample.axle_temp_c, policy.min_temp_c, policy.max_temp_c):
        return False, 0.0, "out_of_range_axle_temp"
    if not math.isfinite(sample.ambient_c) or _matches_sentinel(
        sample.ambient_c, policy.sentinel_temps
    ):
        return False, 0.0, "sentinel_ambient"
    if not _is_finite_physical(sample.ambient_c, policy.min_temp_c, 80.0):
        return False, 0.0, "out_of_range_ambient"
    if not _is_finite_physical(sample.speed_kmh, 0.0, policy.max_speed_kmh):
        return False, 0.0, "invalid_speed"
    if not _is_finite_physical(sample.axle_load_kn, 0.0, policy.max_load_kn):
        return False, 0.0, "invalid_load"
    if not math.isfinite(sample.target_rise_c):
        return False, 0.0, "nonfinite_target"
    return True, 1.0, "active"


def _is_future_window(sample: AxleTelemetrySample, policy: ConsistIntakePolicy) -> bool:
    return (
        sample.timestamp_s > policy.cutoff_ts
        or sample.station_seq > policy.cutoff_station_seq
    )


def ingest_consist_batch(
    shard_id: str,
    samples: Iterable[AxleTelemetrySample],
    policy: ConsistIntakePolicy,
    enforce_epoch: bool = True,
) -> ConsistSliceBatch:
    """Validate, mask, quarantine future/stale rows, and canonicalize a shard."""
    accepted: list[MaskedAxleFrame] = []
    future_rows: list[AxleTelemetrySample] = []
    stale_rows: list[AxleTelemetrySample] = []
    raw_count = 0
    active_count = 0
    masked_count = 0

    for sample in samples:
        raw_count += 1
        if _is_future_window(sample, policy):
            future_rows.append(sample)
            continue
        if enforce_epoch and sample.rule_epoch != policy.active_rule_epoch:
            stale_rows.append(sample)
            continue
        active, mask_weight, reason = evaluate_probe_mask(sample, policy)
        frame = MaskedAxleFrame(
            sample=sample,
            sort_key=canonical_sample_key(sample),
            active=active,
            mask_weight=mask_weight,
            mask_reason=reason,
        )
        accepted.append(frame)
        if active:
            active_count += 1
        else:
            masked_count += 1

    accepted.sort(key=lambda item: item.sort_key)
    future_rows.sort(key=canonical_sample_key)
    stale_rows.sort(key=canonical_sample_key)

    return ConsistSliceBatch(
        shard_id=shard_id,
        rule_epoch=policy.active_rule_epoch,
        frames=tuple(accepted),
        future_quarantined=tuple(future_rows),
        epoch_mismatched=tuple(stale_rows),
        total_raw=raw_count,
        active_count=active_count,
        masked_count=masked_count,
        future_leaked_count=len(future_rows),
        epoch_rejected_count=len(stale_rows),
    )


def partition_into_micro_batches(
    batch: ConsistSliceBatch,
    micro_size: int,
) -> tuple[ConsistSliceBatch, ...]:
    """Split a canonical ConsistSliceBatch into deterministic micro-batches."""
    if micro_size <= 0:
        raise ValueError("micro_size must be positive")
    frames = batch.frames
    if not frames:
        return ()
    chunks: list[ConsistSliceBatch] = []
    for idx in range(0, len(frames), micro_size):
        sub = frames[idx : idx + micro_size]
        act = sum(1 for item in sub if item.active)
        msk = len(sub) - act
        chunks.append(
            ConsistSliceBatch(
                shard_id=f"{batch.shard_id}#mb{idx // micro_size}",
                rule_epoch=batch.rule_epoch,
                frames=sub,
                total_raw=len(sub),
                active_count=act,
                masked_count=msk,
            )
        )
    return tuple(chunks)


def slice_by_trainset_shard(
    samples: Iterable[AxleTelemetrySample],
    policy: ConsistIntakePolicy,
) -> tuple[ConsistSliceBatch, ...]:
    """Group incoming samples by trainset_id and consist_slot into shard batches."""
    grouped: dict[tuple[str, int], list[AxleTelemetrySample]] = {}
    for sample in samples:
        key = (sample.trainset_id, sample.consist_slot)
        grouped.setdefault(key, []).append(sample)

    batches: list[ConsistSliceBatch] = []
    for (trainset_id, slot), rows in sorted(grouped.items()):
        shard_id = f"{trainset_id}:slot{slot}"
        batches.append(ingest_consist_batch(shard_id, rows, policy))
    return tuple(batches)
