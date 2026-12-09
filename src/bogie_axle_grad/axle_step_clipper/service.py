"""Gradient accumulation stepping, L2 norm clipping, and step decay."""

import math
from typing import Sequence

from ..bearing_heat_sum.contracts import ThermalGradientAccumulator
from .contracts import AxleStepConfig, StepUpdateReceipt, WearModelState


def create_initial_model_state(
    rule_epoch: int,
    feature_dim: int = 4,
    initial_weights: Sequence[float] | None = None,
    initial_bias: float = 0.0,
) -> WearModelState:
    """Construct a clean WearModelState bound to a specific rule epoch."""
    if feature_dim <= 0:
        raise ValueError("feature_dim must be positive")
    if initial_weights is None:
        weights = tuple(0.0 for _ in range(feature_dim))
    else:
        if len(initial_weights) != feature_dim:
            raise ValueError("initial_weights length does not match feature_dim")
        weights = tuple(float(w) for w in initial_weights)
    return WearModelState(
        rule_epoch=rule_epoch,
        weights=weights,
        bias=float(initial_bias),
        step_index=0,
        active_samples=0,
        last_grad_norm=0.0,
        last_clipped=False,
    )


def compute_effective_lr(config: AxleStepConfig, step_index: int) -> float:
    """Compute inverse-time step-decayed learning rate."""
    if config.lr_base <= 0.0:
        raise ValueError("lr_base must be positive")
    if config.decay_rate < 0.0:
        raise ValueError("decay_rate must be non-negative")
    return config.lr_base / (1.0 + config.decay_rate * max(0, step_index))


def clip_gradient_vector(
    grads: Sequence[float],
    bias_grad: float,
    clip_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Scale gradient vector if its global L2 norm exceeds clip_norm."""
    if clip_norm <= 0.0:
        raise ValueError("clip_norm must be positive")
    sq_sum = math.fsum(g * g for g in grads) + (bias_grad * bias_grad)
    raw_norm = math.sqrt(sq_sum)
    if not math.isfinite(raw_norm):
        raise ValueError("Non-finite gradient norm encountered")
    if raw_norm > clip_norm:
        scale = clip_norm / raw_norm
        clipped_grads = tuple(g * scale for g in grads)
        clipped_bias = bias_grad * scale
        return clipped_grads, clipped_bias, raw_norm, clip_norm, True
    return tuple(float(g) for g in grads), float(bias_grad), raw_norm, raw_norm, False


def predict_axle_rise(state: WearModelState, features: Sequence[float]) -> float:
    """Evaluate predicted bearing temperature rise for a single feature vector."""
    if len(features) != len(state.weights):
        raise ValueError("Feature vector dimension mismatch")
    total = state.bias
    for w, x in zip(state.weights, features):
        total += w * x
    return total


def apply_accumulated_gradient(
    state: WearModelState,
    accumulator: ThermalGradientAccumulator,
    config: AxleStepConfig,
) -> tuple[WearModelState, StepUpdateReceipt]:
    """Apply an epoch-verified gradient accumulator to update bearing-wear weights."""
    if accumulator.rule_epoch != state.rule_epoch:
        raise ValueError(
            f"Epoch mismatch in step update: accumulator={accumulator.rule_epoch}, "
            f"model={state.rule_epoch}"
        )
    if accumulator.feature_dim != len(state.weights):
        raise ValueError("Feature dimension mismatch between accumulator and model state")

    if accumulator.active_count <= 0:
        receipt = StepUpdateReceipt(
            rule_epoch=state.rule_epoch,
            previous_step=state.step_index,
            new_step=state.step_index,
            effective_lr=compute_effective_lr(config, state.step_index),
            raw_norm=0.0,
            clipped_norm=0.0,
            applied=False,
            reason="zero_active_samples",
        )
        return state, receipt

    mean_grads = accumulator.mean_gradients()
    mean_bias_grad = accumulator.mean_bias_grad

    reg_grads = [
        g + config.l2_penalty * w
        for g, w in zip(mean_grads, state.weights)
    ]
    clipped_grads, clipped_bias, raw_norm, eff_norm, was_clipped = clip_gradient_vector(
        reg_grads,
        mean_bias_grad,
        config.clip_norm,
    )

    eff_lr = compute_effective_lr(config, state.step_index)
    new_weights = tuple(
        w - eff_lr * g for w, g in zip(state.weights, clipped_grads)
    )
    new_bias = state.bias - eff_lr * clipped_bias
    new_step = state.step_index + 1

    next_state = WearModelState(
        rule_epoch=state.rule_epoch,
        weights=new_weights,
        bias=new_bias,
        step_index=new_step,
        active_samples=state.active_samples + accumulator.active_count,
        last_grad_norm=raw_norm,
        last_clipped=was_clipped,
    )
    receipt = StepUpdateReceipt(
        rule_epoch=state.rule_epoch,
        previous_step=state.step_index,
        new_step=new_step,
        effective_lr=eff_lr,
        raw_norm=raw_norm,
        clipped_norm=eff_norm,
        applied=True,
        reason="clipped_step" if was_clipped else "clean_step",
    )
    return next_state, receipt


def reset_model_for_epoch(
    target_epoch: int,
    weights: Sequence[float],
    bias: float,
    step_index: int = 0,
    active_samples: int = 0,
) -> WearModelState:
    """Restore or reset model parameters cleanly for an active target epoch."""
    return WearModelState(
        rule_epoch=target_epoch,
        weights=tuple(float(w) for w in weights),
        bias=float(bias),
        step_index=max(0, int(step_index)),
        active_samples=max(0, int(active_samples)),
        last_grad_norm=0.0,
        last_clipped=False,
    )
