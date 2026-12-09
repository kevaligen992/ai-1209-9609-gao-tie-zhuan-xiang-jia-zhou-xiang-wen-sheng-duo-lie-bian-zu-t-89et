"""SQLite WAL depot ledger with optimistic locking, idempotency, and rollback."""

from .contracts import (
    EpochFenceError,
    IdempotencyConflictError,
    LedgerHeadSnapshot,
    OptimisticLockError,
    RollbackReceipt,
    ShardCommitReceipt,
    ShardRetractionReceipt,
)
from .service import DepotWalLedger

__all__ = [
    "DepotWalLedger",
    "EpochFenceError",
    "IdempotencyConflictError",
    "LedgerHeadSnapshot",
    "OptimisticLockError",
    "RollbackReceipt",
    "ShardCommitReceipt",
    "ShardRetractionReceipt",
]
