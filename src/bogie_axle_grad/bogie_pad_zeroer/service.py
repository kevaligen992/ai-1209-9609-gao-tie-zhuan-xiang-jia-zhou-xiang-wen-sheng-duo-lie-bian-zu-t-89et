"""Ambient-delta temperature scaling, missing-probe zeroing, and moment guards."""

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from ..consist_axle_feed.contracts import ConsistSliceBatch, MaskedAxleFrame
from .contracts import (
    BaselineRuleSnapshot,
    NormalizedConsistMatrix,
    ThermalMomentState,
    ZeroedFeatureRow,
)

_BRAKE_BIAS = {
    "RELEASED": 0.0,
    "DYNAMIC": 0.35,
    "FRICTION": 0.85,
}
_DECIMAL_PREC = 36


def _raw_ambient_delta(frame: MaskedAxleFrame, rule: BaselineRuleSnapshot) -> float:
    return frame.sample.axle_temp_c - frame.sample.ambient_c - rule.ambient_offset_c


def compute_thermal_moments(
    frames: Iterable[MaskedAxleFrame],
    rule: BaselineRuleSnapshot,
) -> ThermalMomentState:
    """Compute shifted central moments over active frames without offset cancellation."""
    active_deltas = [_raw_ambient_delta(f, rule) for f in frames if f.active]
    count = len(active_deltas)
    if count == 0:
        return ThermalMomentState(
            rule_epoch=rule.rule_epoch,
            active_count=0,
            pivot_c=0.0,
            shifted_sum_c=0.0,
            shifted_sq_sum_c2=0.0,
            mean_delta_c=0.0,
            variance_c2=0.0,
            std_delta_c=0.0,
            flat_temp_guarded=True,
        )

    pivot = min(active_deltas)
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        d_pivot = Decimal.from_float(pivot)
        d_sum = Decimal(0)
        d_sq = Decimal(0)
        for val in active_deltas:
            diff = Decimal.from_float(val) - d_pivot
            d_sum += diff
            d_sq += diff * diff
        d_n = Decimal(count)
        d_mean = d_pivot + (d_sum / d_n)
        d_var = (d_sq - (d_sum * d_sum) / d_n) / d_n
        if d_var < Decimal(0):
            d_var = Decimal(0)
        mean_val = float(d_mean)
        var_val = float(d_var)
        shifted_sum = float(d_sum)
        shifted_sq = float(d_sq)

    std_val = math.sqrt(var_val)
    guarded = std_val <= rule.scale_floor
    return ThermalMomentState(
        rule_epoch=rule.rule_epoch,
        active_count=count,
        pivot_c=pivot,
        shifted_sum_c=shifted_sum,
        shifted_sq_sum_c2=shifted_sq,
        mean_delta_c=mean_val,
        variance_c2=var_val,
        std_delta_c=0.0 if guarded else std_val,
        flat_temp_guarded=guarded,
    )


def merge_thermal_moments(
    states: Sequence[ThermalMomentState],
    scale_floor: float = 1e-6,
) -> ThermalMomentState:
    """Merge multiple shard moment summaries deterministically across epochs."""
    non_empty = [s for s in states if s.active_count > 0]
    if not non_empty:
        epoch = states[0].rule_epoch if states else 1
        return ThermalMomentState(
            rule_epoch=epoch,
            active_count=0,
            pivot_c=0.0,
            shifted_sum_c=0.0,
            shifted_sq_sum_c2=0.0,
            mean_delta_c=0.0,
            variance_c2=0.0,
            std_delta_c=0.0,
            flat_temp_guarded=True,
        )

    epoch = non_empty[0].rule_epoch
    for st in non_empty[1:]:
        if st.rule_epoch != epoch:
            raise ValueError(
                f"Cannot merge moment states across epochs: {epoch} vs {st.rule_epoch}"
            )

    global_pivot = min(st.pivot_c for st in non_empty)
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        d_gp = Decimal.from_float(global_pivot)
        total_n = 0
        total_sum = Decimal(0)
        total_sq = Decimal(0)
        for st in non_empty:
            n_i = Decimal(st.active_count)
            shift = Decimal.from_float(st.pivot_c) - d_gp
            s_i = Decimal.from_float(st.shifted_sum_c)
            sq_i = Decimal.from_float(st.shifted_sq_sum_c2)
            # Re-center shifted power sums onto the shared global minimum pivot.
            recentered_sum = s_i + n_i * shift
            recentered_sq = sq_i + Decimal(2) * shift * s_i + n_i * shift * shift
            total_n += st.active_count
            total_sum += recentered_sum
            total_sq += recentered_sq

        d_n = Decimal(total_n)
        d_mean = d_gp + (total_sum / d_n)
        d_var = (total_sq - (total_sum * total_sum) / d_n) / d_n
        if d_var < Decimal(0):
            d_var = Decimal(0)
        mean_val = float(d_mean)
        var_val = float(d_var)
        sum_val = float(total_sum)
        sq_val = float(total_sq)

    std_val = math.sqrt(var_val)
    guarded = std_val <= scale_floor
    return ThermalMomentState(
        rule_epoch=epoch,
        active_count=total_n,
        pivot_c=global_pivot,
        shifted_sum_c=sum_val,
        shifted_sq_sum_c2=sq_val,
        mean_delta_c=mean_val,
        variance_c2=var_val,
        std_delta_c=0.0 if guarded else std_val,
        flat_temp_guarded=guarded,
    )


def compute_bounded_excursion_weights(
    logits: Sequence[float],
    active_flags: Sequence[bool],
) -> tuple[float, ...]:
    """Normalize extreme thermal excursion logits with max-shift stability."""
    if len(logits) != len(active_flags):
        raise ValueError("logits and active_flags length mismatch")
    active_logits = [
        float(val) for val, act in zip(logits, active_flags) if act and math.isfinite(val)
    ]
    if not active_logits:
        return tuple(0.0 for _ in logits)

    max_logit = max(active_logits)
    exps: list[float] = []
    denom = 0.0
    for val, act in zip(logits, active_flags):
        if not act or not math.isfinite(val):
            exps.append(0.0)
            continue
        shifted = val - max_logit
        term = math.exp(shifted) if shifted > -745.0 else 0.0
        exps.append(term)
        denom += term

    if denom <= 0.0:
        active_total = sum(1 for act in active_flags if act)
        uniform = 1.0 / active_total if active_total > 0 else 0.0
        return tuple(uniform if act else 0.0 for act in active_flags)
    return tuple(val / denom if act else 0.0 for val, act in zip(exps, active_flags))


def _clip_feature(value: float, limit: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(-limit, min(limit, value))


def project_consist_features(
    batch: ConsistSliceBatch,
    rule: BaselineRuleSnapshot,
    shared_moment: ThermalMomentState | None = None,
) -> NormalizedConsistMatrix:
    """Project masked consist frames into ambient-delta feature vectors."""
    if batch.rule_epoch != rule.rule_epoch:
        raise ValueError(
            f"Batch epoch {batch.rule_epoch} does not match rule epoch {rule.rule_epoch}"
        )

    moment = shared_moment if shared_moment is not None else compute_thermal_moments(batch.frames, rule)
    if moment.rule_epoch != rule.rule_epoch:
        raise ValueError(
            f"Moment epoch {moment.rule_epoch} does not match rule epoch {rule.rule_epoch}"
        )

    raw_deltas: list[float] = []
    raw_logits: list[float] = []
    active_flags: list[bool] = []
    denom_std = moment.std_delta_c if not moment.flat_temp_guarded else 1.0

    for frame in batch.frames:
        if not frame.active:
            raw_deltas.append(0.0)
            raw_logits.append(0.0)
            active_flags.append(False)
            continue
        delta_c = _raw_ambient_delta(frame, rule)
        excursion = rule.alpha_gain * abs(delta_c - moment.mean_delta_c) / denom_std
        raw_deltas.append(delta_c)
        raw_logits.append(excursion)
        active_flags.append(True)

    weights = compute_bounded_excursion_weights(raw_logits, active_flags)

    rows: list[ZeroedFeatureRow] = []
    for frame, delta_c, exc_w in zip(batch.frames, raw_deltas, weights):
        if not frame.active:
            rows.append(
                ZeroedFeatureRow(
                    reading_id=frame.sample.reading_id,
                    trainset_id=frame.sample.trainset_id,
                    sort_key=frame.sort_key,
                    active=False,
                    mask_weight=0.0,
                    raw_delta_c=0.0,
                    z_delta_c=0.0,
                    excursion_weight=0.0,
                    features=(0.0, 0.0, 0.0, 0.0),
                    target_rise_c=0.0,
                )
            )
            continue

        z_delta = 0.0 if moment.flat_temp_guarded else _clip_feature(
            (delta_c - moment.mean_delta_c) / moment.std_delta_c, rule.beta_clip
        )
        pivot_gap = _clip_feature((delta_c - rule.temp_pivot_c) / 20.0, rule.beta_clip)
        speed_norm = frame.sample.speed_kmh / 350.0
        load_brake = (frame.sample.axle_load_kn / 170.0) + _BRAKE_BIAS[frame.sample.brake_state]
        channel_bias = 0.15 if frame.sample.probe_channel == "IR" else 0.05
        features = (
            z_delta + pivot_gap * 0.25,
            speed_norm,
            load_brake,
            channel_bias,
        )
        rows.append(
            ZeroedFeatureRow(
                reading_id=frame.sample.reading_id,
                trainset_id=frame.sample.trainset_id,
                sort_key=frame.sort_key,
                active=True,
                mask_weight=frame.mask_weight,
                raw_delta_c=delta_c,
                z_delta_c=z_delta,
                excursion_weight=exc_w,
                features=features,
                target_rise_c=frame.sample.target_rise_c,
            )
        )

    return NormalizedConsistMatrix(
        shard_id=batch.shard_id,
        rule_epoch=rule.rule_epoch,
        rows=tuple(rows),
        moment_state=moment,
        active_count=batch.active_count,
        masked_count=batch.masked_count,
        max_timestamp_s=batch.max_timestamp_s,
        max_station_seq=batch.max_station_seq,
    )
