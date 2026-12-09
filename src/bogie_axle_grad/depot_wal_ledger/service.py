"""SQLite WAL persistence for baseline rules, checkpoints, and shard deltas."""

from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from typing import Sequence

from ..axle_step_clipper.contracts import AxleStepConfig, WearModelState
from ..bearing_heat_sum.contracts import ShardThermalDelta, ThermalGradientAccumulator
from ..bogie_pad_zeroer.contracts import BaselineRuleSnapshot
from .contracts import (
    EpochFenceError,
    IdempotencyConflictError,
    LedgerHeadSnapshot,
    OptimisticLockError,
    RollbackReceipt,
    ShardCommitReceipt,
    ShardRetractionReceipt,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS baseline_rules (
    rule_epoch INTEGER PRIMARY KEY,
    ambient_offset_c REAL NOT NULL,
    temp_pivot_c REAL NOT NULL,
    scale_floor REAL NOT NULL,
    alpha_gain REAL NOT NULL,
    beta_clip REAL NOT NULL,
    lr_base REAL NOT NULL,
    decay_rate REAL NOT NULL,
    clip_norm REAL NOT NULL,
    l2_penalty REAL NOT NULL,
    spike_threshold REAL NOT NULL,
    damping_floor REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS depot_ledger_meta (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    active_epoch INTEGER NOT NULL,
    lock_rev INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_checkpoints (
    ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_epoch INTEGER NOT NULL,
    lock_rev INTEGER NOT NULL,
    weights_json TEXT NOT NULL,
    bias REAL NOT NULL,
    step_index INTEGER NOT NULL,
    active_samples INTEGER NOT NULL,
    grad_ticks_json TEXT NOT NULL,
    bias_grad_tick INTEGER NOT NULL,
    sq_err_tick INTEGER NOT NULL,
    applied_shards_json TEXT NOT NULL,
    is_head INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS committed_shards (
    shard_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    payload_digest TEXT NOT NULL,
    rule_epoch INTEGER NOT NULL,
    grad_ticks_json TEXT NOT NULL,
    bias_grad_tick INTEGER NOT NULL,
    sq_err_tick INTEGER NOT NULL,
    active_count INTEGER NOT NULL,
    masked_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    lock_rev_committed INTEGER NOT NULL,
    committed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    rule_epoch INTEGER NOT NULL,
    shard_id TEXT,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _delta_digest(delta: ShardThermalDelta) -> str:
    payload = json.dumps(
        {
            "shard_id": delta.shard_id,
            "rule_epoch": delta.rule_epoch,
            "grad_ticks": list(delta.grad_ticks),
            "bias_grad_tick": delta.bias_grad_tick,
            "active_count": delta.active_count,
            "masked_count": delta.masked_count,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DepotWalLedger:
    """Transactional SQLite WAL ledger managing epochs, checkpoints, and shards."""

    def __init__(self, db_path: str = ":memory:", feature_dim: int = 4) -> None:
        self.db_path = db_path
        self.feature_dim = feature_dim
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
        self.journal_mode = str(mode_row[0]) if mode_row else "unknown"
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def _begin_immediate(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _log_event(self, event_type: str, rule_epoch: int, shard_id: str | None, detail: str) -> None:
        self._conn.execute(
            "INSERT INTO ledger_audit_events (event_type, rule_epoch, shard_id, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (event_type, rule_epoch, shard_id, detail, _utc_now()),
        )

    def publish_rule_epoch(
        self,
        rule: BaselineRuleSnapshot,
        step_config: AxleStepConfig,
        spike_threshold: float = 6.5,
        damping_floor: float = 0.15,
        initial_weights: Sequence[float] | None = None,
        initial_bias: float = 0.0,
    ) -> LedgerHeadSnapshot:
        """Register and activate a baseline rule epoch with a clean checkpoint."""
        now = _utc_now()
        weights = (
            [0.0] * self.feature_dim
            if initial_weights is None
            else [float(w) for w in initial_weights]
        )
        zero_ticks = [0] * self.feature_dim
        self._begin_immediate()
        try:
            self._conn.execute("UPDATE baseline_rules SET is_active = 0")
            self._conn.execute(
                "INSERT OR REPLACE INTO baseline_rules ("
                "rule_epoch, ambient_offset_c, temp_pivot_c, scale_floor, alpha_gain, "
                "beta_clip, lr_base, decay_rate, clip_norm, l2_penalty, spike_threshold, "
                "damping_floor, is_active, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    rule.rule_epoch,
                    rule.ambient_offset_c,
                    rule.temp_pivot_c,
                    rule.scale_floor,
                    rule.alpha_gain,
                    rule.beta_clip,
                    step_config.lr_base,
                    step_config.decay_rate,
                    step_config.clip_norm,
                    step_config.l2_penalty,
                    spike_threshold,
                    damping_floor,
                    now,
                ),
            )
            meta = self._conn.execute(
                "SELECT lock_rev FROM depot_ledger_meta WHERE singleton_id = 1"
            ).fetchone()
            next_rev = (int(meta["lock_rev"]) + 1) if meta else 1
            self._conn.execute(
                "INSERT OR REPLACE INTO depot_ledger_meta (singleton_id, active_epoch, lock_rev, updated_at) "
                "VALUES (1, ?, ?, ?)",
                (rule.rule_epoch, next_rev, now),
            )
            self._conn.execute("UPDATE model_checkpoints SET is_head = 0")
            self._conn.execute(
                "INSERT INTO model_checkpoints ("
                "rule_epoch, lock_rev, weights_json, bias, step_index, active_samples, "
                "grad_ticks_json, bias_grad_tick, sq_err_tick, applied_shards_json, is_head, created_at"
                ") VALUES (?, ?, ?, ?, 0, 0, ?, 0, 0, '[]', 1, ?)",
                (
                    rule.rule_epoch,
                    next_rev,
                    json.dumps(weights),
                    float(initial_bias),
                    json.dumps(zero_ticks),
                    now,
                ),
            )
            self._log_event("PUBLISH_EPOCH", rule.rule_epoch, None, f"lock_rev={next_rev}")
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_head_snapshot()

    def get_head_snapshot(self) -> LedgerHeadSnapshot:
        """Load the current active epoch, rule, model weights, and accumulator."""
        meta = self._conn.execute(
            "SELECT active_epoch, lock_rev FROM depot_ledger_meta WHERE singleton_id = 1"
        ).fetchone()
        if meta is None:
            raise RuntimeError("Depot WAL ledger has not been initialized")
        active_epoch = int(meta["active_epoch"])
        lock_rev = int(meta["lock_rev"])

        rule_row = self._conn.execute(
            "SELECT * FROM baseline_rules WHERE rule_epoch = ?", (active_epoch,)
        ).fetchone()
        ckpt_row = self._conn.execute(
            "SELECT * FROM model_checkpoints WHERE is_head = 1 ORDER BY ckpt_id DESC LIMIT 1"
        ).fetchone()
        if rule_row is None or ckpt_row is None:
            raise RuntimeError("Depot WAL ledger metadata is inconsistent")

        rule = BaselineRuleSnapshot(
            rule_epoch=int(rule_row["rule_epoch"]),
            ambient_offset_c=float(rule_row["ambient_offset_c"]),
            temp_pivot_c=float(rule_row["temp_pivot_c"]),
            scale_floor=float(rule_row["scale_floor"]),
            alpha_gain=float(rule_row["alpha_gain"]),
            beta_clip=float(rule_row["beta_clip"]),
        )
        step_cfg = AxleStepConfig(
            lr_base=float(rule_row["lr_base"]),
            decay_rate=float(rule_row["decay_rate"]),
            clip_norm=float(rule_row["clip_norm"]),
            l2_penalty=float(rule_row["l2_penalty"]),
        )
        weights = tuple(float(v) for v in json.loads(ckpt_row["weights_json"]))
        grad_ticks = tuple(int(v) for v in json.loads(ckpt_row["grad_ticks_json"]))
        shards = tuple(str(s) for s in json.loads(ckpt_row["applied_shards_json"]))
        model_state = WearModelState(
            rule_epoch=int(ckpt_row["rule_epoch"]),
            weights=weights,
            bias=float(ckpt_row["bias"]),
            step_index=int(ckpt_row["step_index"]),
            active_samples=int(ckpt_row["active_samples"]),
        )
        acc = ThermalGradientAccumulator(
            rule_epoch=int(ckpt_row["rule_epoch"]),
            feature_dim=len(grad_ticks),
            active_count=int(ckpt_row["active_samples"]),
            masked_count=0,
            grad_ticks=grad_ticks,
            bias_grad_tick=int(ckpt_row["bias_grad_tick"]),
            sq_err_tick=int(ckpt_row["sq_err_tick"]),
            applied_shards=shards,
        )

        counts = {
            row["status"]: int(row["cnt"])
            for row in self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM committed_shards GROUP BY status"
            ).fetchall()
        }
        return LedgerHeadSnapshot(
            active_epoch=active_epoch,
            lock_rev=lock_rev,
            rule=rule,
            step_config=step_cfg,
            spike_threshold=float(rule_row["spike_threshold"]),
            damping_floor=float(rule_row["damping_floor"]),
            model_state=model_state,
            accumulator=acc,
            committed_count=counts.get("COMMITTED", 0),
            retracted_count=counts.get("RETRACTED", 0),
            quarantined_count=counts.get("QUARANTINED", 0),
            journal_mode=self.journal_mode,
        )

    def lookup_idempotent_receipt(
        self,
        idempotency_key: str,
        request_digest: str,
    ) -> ShardCommitReceipt | None:
        """Check whether an idempotency_key already committed with the given digest."""
        existing = self._conn.execute(
            "SELECT shard_id, payload_digest, rule_epoch, status, lock_rev_committed "
            "FROM committed_shards WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing is None:
            return None
        if str(existing["payload_digest"]) != request_digest:
            raise IdempotencyConflictError(
                f"Idempotency key {idempotency_key} reused with conflicting shard payload"
            )
        return ShardCommitReceipt(
            shard_id=str(existing["shard_id"]),
            idempotency_key=idempotency_key,
            rule_epoch=int(existing["rule_epoch"]),
            lock_rev=int(existing["lock_rev_committed"]),
            deduplicated=True,
            status=str(existing["status"]),
        )

    def commit_shard_delta(
        self,
        delta: ShardThermalDelta,
        next_model_state: WearModelState,
        idempotency_key: str,
        expected_lock_rev: int,
        request_digest: str | None = None,
    ) -> ShardCommitReceipt:
        """Atomically commit a shard delta using optimistic locking and idempotency."""
        digest = request_digest if request_digest is not None else _delta_digest(delta)
        now = _utc_now()
        self._begin_immediate()
        try:
            existing = self._conn.execute(
                "SELECT shard_id, payload_digest, rule_epoch, status, lock_rev_committed "
                "FROM committed_shards WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if existing["payload_digest"] != digest:
                    raise IdempotencyConflictError(
                        f"Idempotency key {idempotency_key} reused with conflicting shard payload"
                    )
                self._conn.execute("COMMIT")
                return ShardCommitReceipt(
                    shard_id=str(existing["shard_id"]),
                    idempotency_key=idempotency_key,
                    rule_epoch=int(existing["rule_epoch"]),
                    lock_rev=int(existing["lock_rev_committed"]),
                    deduplicated=True,
                    status=str(existing["status"]),
                )

            meta = self._conn.execute(
                "SELECT active_epoch, lock_rev FROM depot_ledger_meta WHERE singleton_id = 1"
            ).fetchone()
            if meta is None:
                raise RuntimeError("Depot WAL ledger not initialized")
            active_epoch = int(meta["active_epoch"])
            cur_rev = int(meta["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"Optimistic lock mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            if delta.rule_epoch != active_epoch or next_model_state.rule_epoch != active_epoch:
                raise EpochFenceError(
                    f"Stale epoch commit rejected: shard={delta.rule_epoch}, active={active_epoch}"
                )

            ckpt = self._conn.execute(
                "SELECT * FROM model_checkpoints WHERE is_head = 1 ORDER BY ckpt_id DESC LIMIT 1"
            ).fetchone()
            cur_ticks = [int(v) for v in json.loads(ckpt["grad_ticks_json"])]
            new_ticks = [a + b for a, b in zip(cur_ticks, delta.grad_ticks)]
            new_bias_tick = int(ckpt["bias_grad_tick"]) + delta.bias_grad_tick
            new_sq_err = int(ckpt["sq_err_tick"]) + delta.sq_err_tick
            shards = sorted(set(json.loads(ckpt["applied_shards_json"])) | {delta.shard_id})
            next_rev = cur_rev + 1

            self._conn.execute(
                "INSERT INTO committed_shards ("
                "shard_id, idempotency_key, payload_digest, rule_epoch, grad_ticks_json, "
                "bias_grad_tick, sq_err_tick, active_count, masked_count, status, "
                "lock_rev_committed, committed_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)",
                (
                    delta.shard_id,
                    idempotency_key,
                    digest,
                    delta.rule_epoch,
                    json.dumps(list(delta.grad_ticks)),
                    delta.bias_grad_tick,
                    delta.sq_err_tick,
                    delta.active_count,
                    delta.masked_count,
                    next_rev,
                    now,
                ),
            )
            self._conn.execute("UPDATE model_checkpoints SET is_head = 0")
            self._conn.execute(
                "INSERT INTO model_checkpoints ("
                "rule_epoch, lock_rev, weights_json, bias, step_index, active_samples, "
                "grad_ticks_json, bias_grad_tick, sq_err_tick, applied_shards_json, is_head, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    active_epoch,
                    next_rev,
                    json.dumps(list(next_model_state.weights)),
                    next_model_state.bias,
                    next_model_state.step_index,
                    int(ckpt["active_samples"]) + delta.active_count,
                    json.dumps(new_ticks),
                    new_bias_tick,
                    new_sq_err,
                    json.dumps(shards),
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE depot_ledger_meta SET lock_rev = ?, updated_at = ? WHERE singleton_id = 1",
                (next_rev, now),
            )
            self._log_event("SHARD_COMMIT", active_epoch, delta.shard_id, f"rev={next_rev}")
            self._conn.execute("COMMIT")
            return ShardCommitReceipt(
                shard_id=delta.shard_id,
                idempotency_key=idempotency_key,
                rule_epoch=active_epoch,
                lock_rev=next_rev,
                deduplicated=False,
                status="COMMITTED",
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_shard(
        self,
        shard_id: str,
        expected_lock_rev: int,
    ) -> ShardRetractionReceipt:
        """Retract a committed shard from the active epoch accumulator atomically."""
        now = _utc_now()
        self._begin_immediate()
        try:
            meta = self._conn.execute(
                "SELECT active_epoch, lock_rev FROM depot_ledger_meta WHERE singleton_id = 1"
            ).fetchone()
            if meta is None:
                raise RuntimeError("Depot WAL ledger not initialized")
            active_epoch = int(meta["active_epoch"])
            cur_rev = int(meta["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"Optimistic lock mismatch on retract: expected {expected_lock_rev}, actual {cur_rev}"
                )

            shard = self._conn.execute(
                "SELECT * FROM committed_shards WHERE shard_id = ?", (shard_id,)
            ).fetchone()
            if shard is None:
                raise KeyError(f"Unknown shard_id: {shard_id}")
            if str(shard["status"]) != "COMMITTED":
                raise ValueError(f"Shard {shard_id} cannot be retracted from status {shard['status']}")
            if int(shard["rule_epoch"]) != active_epoch:
                raise EpochFenceError(
                    f"Shard {shard_id} belongs to epoch {shard['rule_epoch']}, active is {active_epoch}"
                )

            ckpt = self._conn.execute(
                "SELECT * FROM model_checkpoints WHERE is_head = 1 ORDER BY ckpt_id DESC LIMIT 1"
            ).fetchone()
            cur_ticks = [int(v) for v in json.loads(ckpt["grad_ticks_json"])]
            shard_ticks = [int(v) for v in json.loads(shard["grad_ticks_json"])]
            new_ticks = [a - b for a, b in zip(cur_ticks, shard_ticks)]
            rem_active = max(0, int(ckpt["active_samples"]) - int(shard["active_count"]))
            new_bias_tick = int(ckpt["bias_grad_tick"]) - int(shard["bias_grad_tick"])
            new_sq_err = max(0, int(ckpt["sq_err_tick"]) - int(shard["sq_err_tick"]))
            shards = [s for s in json.loads(ckpt["applied_shards_json"]) if s != shard_id]
            next_rev = cur_rev + 1

            self._conn.execute(
                "UPDATE committed_shards SET status = 'RETRACTED' WHERE shard_id = ?",
                (shard_id,),
            )
            self._conn.execute("UPDATE model_checkpoints SET is_head = 0")
            self._conn.execute(
                "INSERT INTO model_checkpoints ("
                "rule_epoch, lock_rev, weights_json, bias, step_index, active_samples, "
                "grad_ticks_json, bias_grad_tick, sq_err_tick, applied_shards_json, is_head, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    active_epoch,
                    next_rev,
                    ckpt["weights_json"],
                    float(ckpt["bias"]),
                    int(ckpt["step_index"]),
                    rem_active,
                    json.dumps(new_ticks),
                    new_bias_tick,
                    new_sq_err,
                    json.dumps(shards),
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE depot_ledger_meta SET lock_rev = ?, updated_at = ? WHERE singleton_id = 1",
                (next_rev, now),
            )
            self._log_event("SHARD_RETRACTED", active_epoch, shard_id, f"rev={next_rev}")
            self._conn.execute("COMMIT")
            return ShardRetractionReceipt(
                shard_id=shard_id,
                rule_epoch=active_epoch,
                lock_rev=next_rev,
                retracted_active_count=int(shard["active_count"]),
                remaining_active_count=rem_active,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_epoch(
        self,
        target_epoch: int,
        expected_lock_rev: int,
    ) -> RollbackReceipt:
        """Roll back active baseline rule to target_epoch and quarantine newer shards."""
        now = _utc_now()
        self._begin_immediate()
        try:
            meta = self._conn.execute(
                "SELECT active_epoch, lock_rev FROM depot_ledger_meta WHERE singleton_id = 1"
            ).fetchone()
            if meta is None:
                raise RuntimeError("Depot WAL ledger not initialized")
            prev_epoch = int(meta["active_epoch"])
            cur_rev = int(meta["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"Optimistic lock mismatch on rollback: expected {expected_lock_rev}, actual {cur_rev}"
                )

            rule_row = self._conn.execute(
                "SELECT rule_epoch FROM baseline_rules WHERE rule_epoch = ?", (target_epoch,)
            ).fetchone()
            ckpt_row = self._conn.execute(
                "SELECT * FROM model_checkpoints WHERE rule_epoch = ? ORDER BY ckpt_id DESC LIMIT 1",
                (target_epoch,),
            ).fetchone()
            if rule_row is None or ckpt_row is None:
                raise EpochFenceError(f"No recoverable checkpoint for target_epoch={target_epoch}")

            next_rev = cur_rev + 1
            cur_quar = self._conn.execute(
                "UPDATE committed_shards SET status = 'QUARANTINED' "
                "WHERE rule_epoch != ? AND status = 'COMMITTED'",
                (target_epoch,),
            )
            quarantined_count = cur_quar.rowcount

            self._conn.execute("UPDATE baseline_rules SET is_active = 0")
            self._conn.execute(
                "UPDATE baseline_rules SET is_active = 1 WHERE rule_epoch = ?",
                (target_epoch,),
            )
            self._conn.execute("UPDATE model_checkpoints SET is_head = 0")
            self._conn.execute(
                "INSERT INTO model_checkpoints ("
                "rule_epoch, lock_rev, weights_json, bias, step_index, active_samples, "
                "grad_ticks_json, bias_grad_tick, sq_err_tick, applied_shards_json, is_head, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    target_epoch,
                    next_rev,
                    ckpt_row["weights_json"],
                    float(ckpt_row["bias"]),
                    int(ckpt_row["step_index"]),
                    int(ckpt_row["active_samples"]),
                    ckpt_row["grad_ticks_json"],
                    int(ckpt_row["bias_grad_tick"]),
                    int(ckpt_row["sq_err_tick"]),
                    ckpt_row["applied_shards_json"],
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE depot_ledger_meta SET active_epoch = ?, lock_rev = ?, updated_at = ? "
                "WHERE singleton_id = 1",
                (target_epoch, next_rev, now),
            )
            self._log_event(
                "EPOCH_ROLLBACK",
                target_epoch,
                None,
                f"from={prev_epoch} to={target_epoch} quarantined={quarantined_count}",
            )
            self._conn.execute("COMMIT")
            return RollbackReceipt(
                previous_epoch=prev_epoch,
                restored_epoch=target_epoch,
                lock_rev=next_rev,
                quarantined_shards=quarantined_count,
                restored_step_index=int(ckpt_row["step_index"]),
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_audit_events(self, limit: int = 20) -> tuple[dict[str, object], ...]:
        """Return recent WAL audit log entries ordered newest first."""
        rows = self._conn.execute(
            "SELECT event_id, event_type, rule_epoch, shard_id, detail, created_at "
            "FROM ledger_audit_events ORDER BY event_id DESC LIMIT ?",
            (max(1, limit),),
        ).fetchall()
        return tuple(dict(row) for row in rows)
