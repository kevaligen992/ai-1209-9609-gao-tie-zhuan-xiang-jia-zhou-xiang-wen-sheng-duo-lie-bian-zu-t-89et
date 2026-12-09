"""Public contracts for bearing-wear parameter stepping and norm clipping."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AxleStepConfig:
    """Hyperparameters for clipped bearing-wear gradient updates."""

    lr_base: float = 0.05
    decay_rate: float = 0.02
    clip_norm: float = 2.5
    l2_penalty: float = 0.001


@dataclass(frozen=True, slots=True)
class WearModelState:
    """Immutable bearing-wear regression weights bound to a baseline rule epoch."""

    rule_epoch: int
    weights: tuple[float, ...]
    bias: float
    step_index: int = 0
    active_samples: int = 0
    last_grad_norm: float = 0.0
    last_clipped: bool = False


@dataclass(frozen=True, slots=True)
class StepUpdateReceipt:
    """Diagnostic summary of a single parameter update attempt."""

    rule_epoch: int
    previous_step: int
    new_step: int
    effective_lr: float
    raw_norm: float
    clipped_norm: float
    applied: bool
    reason: str
