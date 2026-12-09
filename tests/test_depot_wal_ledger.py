"""Unit tests for depot_wal_ledger WAL persistence, locks, idempotency, and rollback."""

from pathlib import Path
import tempfile
import unittest

from bogie_axle_grad.axle_step_clipper import AxleStepConfig, WearModelState
from bogie_axle_grad.bearing_heat_sum import ShardThermalDelta
from bogie_axle_grad.bogie_pad_zeroer import BaselineRuleSnapshot
from bogie_axle_grad.depot_wal_ledger import (
    DepotWalLedger,
    EpochFenceError,
    IdempotencyConflictError,
    OptimisticLockError,
)


def _delta(shard_id: str, epoch: int = 1, tick: int = 10_000, active: int = 4) -> ShardThermalDelta:
    return ShardThermalDelta(
        shard_id=shard_id,
        rule_epoch=epoch,
        feature_dim=4,
        active_count=active,
        masked_count=1,
        grad_ticks=(tick, tick * 2, tick * 3, tick * 4),
        bias_grad_tick=tick,
        sq_err_tick=tick * 5,
        max_timestamp_s=1_700_000_050,
        max_station_seq=15,
    )


class TestDepotWalLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = DepotWalLedger(db_path=":memory:", feature_dim=4)
        self.rule1 = BaselineRuleSnapshot(rule_epoch=1, ambient_offset_c=2.5)
        self.step_cfg = AxleStepConfig(lr_base=0.05, decay_rate=0.02, clip_norm=2.5)
        self.head = self.ledger.publish_rule_epoch(
            self.rule1,
            self.step_cfg,
            initial_weights=(0.3, 0.2, 0.1, 0.05),
            initial_bias=1.0,
        )

    def tearDown(self) -> None:
        self.ledger.close()

    def test_optimistic_lock_and_idempotent_commit(self) -> None:
        d1 = _delta("shard-a", epoch=1, tick=1_000, active=4)
        m1 = WearModelState(rule_epoch=1, weights=(0.29, 0.19, 0.09, 0.04), bias=0.99, step_index=1, active_samples=4)

        with self.assertRaises(OptimisticLockError):
            self.ledger.commit_shard_delta(d1, m1, "idem-a", expected_lock_rev=self.head.lock_rev + 5)

        r1 = self.ledger.commit_shard_delta(d1, m1, "idem-a", expected_lock_rev=self.head.lock_rev)
        self.assertFalse(r1.deduplicated)
        self.assertEqual(r1.lock_rev, self.head.lock_rev + 1)

        # Replaying same idempotency_key returns existing receipt without advancing lock_rev.
        r1_dup = self.ledger.commit_shard_delta(d1, m1, "idem-a", expected_lock_rev=999)
        self.assertTrue(r1_dup.deduplicated)
        self.assertEqual(r1_dup.lock_rev, r1.lock_rev)

    def test_idempotency_key_payload_conflict_rejected(self) -> None:
        d1 = _delta("shard-a", epoch=1, tick=1_000, active=4)
        m1 = WearModelState(rule_epoch=1, weights=(0.29, 0.19, 0.09, 0.04), bias=0.99, step_index=1, active_samples=4)
        self.ledger.commit_shard_delta(d1, m1, "idem-shared", expected_lock_rev=self.head.lock_rev)

        d_other = _delta("shard-a", epoch=1, tick=9_999, active=4)
        with self.assertRaises(IdempotencyConflictError):
            self.ledger.commit_shard_delta(d_other, m1, "idem-shared", expected_lock_rev=self.head.lock_rev + 1)

    def test_late_shard_retraction_and_wal_file_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "depot.sqlite3")
            wal_ledger = DepotWalLedger(db_path=db_file, feature_dim=4)
            try:
                h0 = wal_ledger.publish_rule_epoch(self.rule1, self.step_cfg)
                self.assertEqual(h0.journal_mode.lower(), "wal")
                d1 = _delta("s1", epoch=1, tick=2_000, active=3)
                d2 = _delta("s2", epoch=1, tick=5_000, active=5)
                m1 = WearModelState(1, (0.1, 0.1, 0.1, 0.1), 0.5, 1, 3)
                m2 = WearModelState(1, (0.2, 0.2, 0.2, 0.2), 0.6, 2, 8)
                c1 = wal_ledger.commit_shard_delta(d1, m1, "k1", h0.lock_rev)
                c2 = wal_ledger.commit_shard_delta(d2, m2, "k2", c1.lock_rev)

                ret = wal_ledger.retract_shard("s2", expected_lock_rev=c2.lock_rev)
                self.assertEqual(ret.remaining_active_count, 3)
                h_after = wal_ledger.get_head_snapshot()
                self.assertEqual(h_after.accumulator.grad_ticks, d1.grad_ticks)
                self.assertEqual(h_after.retracted_count, 1)
            finally:
                wal_ledger.close()

            reopened = DepotWalLedger(db_path=db_file, feature_dim=4)
            try:
                recovered = reopened.get_head_snapshot()
                self.assertEqual(recovered.accumulator.grad_ticks, d1.grad_ticks)
            finally:
                reopened.close()

    def test_rollback_isolates_stale_accumulators(self) -> None:
        d1 = _delta("s-ep1", epoch=1, tick=1_500, active=4)
        m1 = WearModelState(1, (0.4, 0.3, 0.2, 0.1), 1.1, 1, 4)
        c1 = self.ledger.commit_shard_delta(d1, m1, "k-ep1", self.head.lock_rev)

        rule2 = BaselineRuleSnapshot(rule_epoch=2, ambient_offset_c=4.0)
        h2 = self.ledger.publish_rule_epoch(rule2, self.step_cfg, initial_weights=m1.weights, initial_bias=m1.bias)
        d2 = _delta("s-ep2", epoch=2, tick=8_000, active=6)
        m2 = WearModelState(2, (0.9, 0.9, 0.9, 0.9), 2.5, 1, 6)
        c2 = self.ledger.commit_shard_delta(d2, m2, "k-ep2", h2.lock_rev)

        rb = self.ledger.rollback_to_epoch(target_epoch=1, expected_lock_rev=c2.lock_rev)
        self.assertEqual(rb.restored_epoch, 1)
        self.assertEqual(rb.quarantined_shards, 1)
        head_post = self.ledger.get_head_snapshot()
        self.assertEqual(head_post.active_epoch, 1)
        self.assertEqual(head_post.model_state.weights, m1.weights)
        self.assertEqual(head_post.quarantined_count, 1)

    def test_stale_epoch_commit_rejected(self) -> None:
        d_stale = _delta("s-old", epoch=99, tick=500, active=2)
        m_stale = WearModelState(99, (0.0, 0.0, 0.0, 0.0), 0.0, 1, 2)
        with self.assertRaises(EpochFenceError):
            self.ledger.commit_shard_delta(d_stale, m_stale, "k-old", self.head.lock_rev)

    def test_audit_events_recorded_on_publish_and_commit(self) -> None:
        d1 = _delta("s-aud", epoch=1, tick=500, active=2)
        m1 = WearModelState(1, (0.2, 0.2, 0.2, 0.2), 1.0, 1, 2)
        self.ledger.commit_shard_delta(d1, m1, "k-aud", self.head.lock_rev)
        events = self.ledger.list_audit_events(limit=5)
        types = [e["event_type"] for e in events]
        self.assertIn("SHARD_COMMIT", types)
        self.assertIn("PUBLISH_EPOCH", types)


if __name__ == "__main__":
    unittest.main()
