"""Bearing-wear model gradient stepping, norm clipping, and epoch isolation."""

from .contracts import AxleStepConfig, StepUpdateReceipt, WearModelState
from .service import (
    apply_accumulated_gradient,
    clip_gradient_vector,
    compute_effective_lr,
    create_initial_model_state,
    predict_axle_rise,
    reset_model_for_epoch,
)

__all__ = [
    "AxleStepConfig",
    "StepUpdateReceipt",
    "WearModelState",
    "apply_accumulated_gradient",
    "clip_gradient_vector",
    "compute_effective_lr",
    "create_initial_model_state",
    "predict_axle_rise",
    "reset_model_for_epoch",
]
