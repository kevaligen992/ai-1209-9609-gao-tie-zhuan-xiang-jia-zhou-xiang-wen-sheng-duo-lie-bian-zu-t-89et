"""Unit tests for bearing_heat_sum deterministic fixed-tick gradient reduction."""

import unittest

from bogie_axle_grad.bearing_heat_sum import (
    compute_shard_thermal_delta,
    create_empty_accumulator,
    fold_shard_delta,
    merge_accumulators,
    reduce_consist_matrices,
    retract_shard_delta,
)
from bogie_axle_grad.bogie_pad_zeroer import (
    BaselineRuleSnapshot,
    NormalizedConsistMatrix,
    ThermalMomentState,
    ZeroedFeatureRow,
)


def _matrix(shard_id: str, rows: tuple[ZeroedFeatureRow, ...], epoch: int = 1) -> NormalizedConsistMatrix:
    act = sum(1 for r in rows if r.active)
    msk = len(rows) - act
    return NormalizedConsistMatrix(
        shard_id=shard_id,
        rule_epoch=epoch,
        rows=rows,
        moment_state=ThermalMomentState(epoch, act, 0.0, 0.0, 0.0, 20.0, 4.0, 2.0, False),
        active_count=act,
        masked_count=msk,
        max_timestamp_s=1_700_000_010,
        max_station_seq=12,
    )


def _row(rid: str, features: tuple[float, float, float, float], target: float, active: bool = True) -> ZeroedFeatureRow:
    return ZeroedFeatureRow(
        reading_id=rid,
        trainset_id="CR400AF-2001",
        sort_key=("CR400AF-2001", 0, 1, 0, 0, "IR", 10, rid),
        active=active,
        mask_weight=1.0 if active else 0.0,
        raw_delta_c=20.0 if active else 0.0,
        z_delta_c=0.5 if active else 0.0,
        excursion_weight=0.5 if active else 0.0,
        features=features if active else (0.0, 0.0, 0.0, 0.0),
        target_rise_c=target if active else 0.0,
    )


class TestBearingHeatSum(unittest.TestCase):
    def setUp(self) -> None:
        self.weights = (0.4, 0.25, 0.1, 0.05)
        self.bias = 1.0
        self.rows = (
            _row("r1", (1.2, 0.8, 0.9, 0.15), 14.5),
            _row("r2", (-0.6, 0.75, 1.1, 0.05), 12.2),
            _row("r3", (0.9, 0.85, 1.4, 0.15), 16.8),
            _row("r4", (99.0, 99.0, 99.0, 99.0), 999.0, active=False),
        )

    def test_order_and_shard_partition_equivalence(self) -> None:
        m_full = _matrix("full", self.rows)
        acc_full = reduce_consist_matrices([m_full], self.weights, self.bias, rule_epoch=1)

        m_a = _matrix("part_a", self.rows[:2])
        m_b = _matrix("part_b", self.rows[2:])
        acc_ab = reduce_consist_matrices([m_a, m_b], self.weights, self.bias, rule_epoch=1)
        acc_ba = reduce_consist_matrices([m_b, m_a], self.weights, self.bias, rule_epoch=1)

        self.assertEqual(acc_full.grad_ticks, acc_ab.grad_ticks)
        self.assertEqual(acc_full.grad_ticks, acc_ba.grad_ticks)
        self.assertEqual(acc_full.bias_grad_tick, acc_ab.bias_grad_tick)
        self.assertEqual(acc_full.active_count, 3)
        self.assertEqual(acc_full.masked_count, 1)

    def test_masked_rows_produce_exact_zero_delta(self) -> None:
        only_masked = _matrix("masked", (_row("m1", (5.0, 5.0, 5.0, 5.0), 50.0, active=False),))
        delta = compute_shard_thermal_delta(only_masked, self.weights, self.bias)
        self.assertEqual(delta.active_count, 0)
        self.assertEqual(delta.grad_ticks, (0, 0, 0, 0))
        self.assertEqual(delta.bias_grad_tick, 0)

    def test_shard_retraction_restores_exact_prior_ticks(self) -> None:
        m_a = _matrix("s1", self.rows[:2])
        m_b = _matrix("s2", self.rows[2:])
        d_a = compute_shard_thermal_delta(m_a, self.weights, self.bias)
        d_b = compute_shard_thermal_delta(m_b, self.weights, self.bias)

        acc0 = create_empty_accumulator(rule_epoch=1, feature_dim=4)
        acc1 = fold_shard_delta(acc0, d_a)
        acc2 = fold_shard_delta(acc1, d_b)
        acc_retracted = retract_shard_delta(acc2, d_b)

        self.assertEqual(acc_retracted.grad_ticks, acc1.grad_ticks)
        self.assertEqual(acc_retracted.bias_grad_tick, acc1.bias_grad_tick)
        self.assertEqual(acc_retracted.active_count, acc1.active_count)
        self.assertEqual(acc_retracted.applied_shards, ("s1",))

    def test_merge_accumulators_across_workers(self) -> None:
        m1 = _matrix("w1", self.rows[:1])
        m2 = _matrix("w2", self.rows[1:2])
        m3 = _matrix("w3", self.rows[2:])
        accs = [
            reduce_consist_matrices([m], self.weights, self.bias, rule_epoch=1)
            for m in (m1, m2, m3)
        ]
        merged = merge_accumulators(accs)
        direct = reduce_consist_matrices([_matrix("all", self.rows)], self.weights, self.bias, rule_epoch=1)
        self.assertEqual(merged.grad_ticks, direct.grad_ticks)
        self.assertEqual(merged.bias_grad_tick, direct.bias_grad_tick)

    def test_cross_epoch_fold_and_retract_blocked(self) -> None:
        acc = create_empty_accumulator(rule_epoch=2, feature_dim=4)
        stale_delta = compute_shard_thermal_delta(_matrix("old", self.rows[:2], epoch=1), self.weights, self.bias)
        with self.assertRaises(ValueError):
            fold_shard_delta(acc, stale_delta)
        with self.assertRaises(ValueError):
            retract_shard_delta(acc, stale_delta)

    def test_nonfinite_bias_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_shard_thermal_delta(_matrix("bad", self.rows[:1]), self.weights, float("nan"))


if __name__ == "__main__":
    unittest.main()
