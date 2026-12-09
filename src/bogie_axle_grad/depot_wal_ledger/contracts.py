"""Public contracts and exceptions for SQLite WAL depot checkpointing."""

from dataclasses import dataclass

from ..axle_step_clipper.contracts import AxleStepConfig, WearModelState
from ..bearing_heat_sum.contracts import ThermalGradientAccumulator
from ..bogie_pad_zeroer.contracts import BaselineRuleSnapshot


class OptimisticLockError(RuntimeError):
    """Raised when expected_lock_rev does not match current WAL ledger revision."""


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency_key is reused with a different shard payload."""


class EpochFenceError(ValueError):
    """Raised when an operation references a stale or mismatched rule epoch."""


@dataclass(frozen=True, slots=True)
class LedgerHeadSnapshot:
    """Consistent view of the active baseline rule, model state, and accumulator."""

    active_epoch: int
    lock_rev: int
    rule: BaselineRuleSnapshot
    step_config: AxleStepConfig
    spike_threshold: float
    damping_floor: float
    model_state: WearModelState
    accumulator: ThermalGradientAccumulator
    committed_count: int
    retracted_count: int
    quarantined_count: int
    journal_mode: str


@dataclass(frozen=True, slots=True)
class ShardCommitReceipt:
    """Result of committing a shard thermal delta into the WAL ledger."""

    shard_id: str
    idempotency_key: str
    rule_epoch: int
    lock_rev: int
    deduplicated: bool
    status: str


@dataclass(frozen=True, slots=True)
class ShardRetractionReceipt:
    """Result of retracting a committed shard from the active epoch accumulator."""

    shard_id: str
    rule_epoch: int
    lock_rev: int
    retracted_active_count: int
    remaining_active_count: int


@dataclass(frozen=True, slots=True)
class RollbackReceipt:
    """Result of rolling back to an earlier baseline rule epoch."""

    previous_epoch: int
    restored_epoch: int
    lock_rev: int
    quarantined_shards: int
    restored_step_index: int
