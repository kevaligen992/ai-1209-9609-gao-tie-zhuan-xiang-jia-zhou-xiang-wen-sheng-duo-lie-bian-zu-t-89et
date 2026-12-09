"""Unit tests for hotbox_spike_gate sun-glint damping and epoch fencing."""

import math
import unittest

from bogie_axle_grad.bearing_heat_sum import ShardThermalDelta
from bogie_axle_grad.bogie_pad_zeroer import (
    BaselineRuleSnapshot,
    project_consist_features,
)
from bogie_axle_grad.consist_axle_feed import (
    AxleTelemetrySample,
    ConsistIntakePolicy,
    ingest_consist_batch,
)
from bogie_axle_grad.hotbox_spike_gate import (
    SpikeGatePolicy,
    compute_bounded_spike_damping,
    evaluate_shard_gate,
    filter_stale_epoch_deltas,
    scale_delta_by_gate,
)


def _sample(rid: str, temp: float, station: int = 10, ts: int = 1_700_000_010, epoch: int = 1) -> AxleTelemetrySample:
    return AxleTelemetrySample(
        reading_id=rid,
        trainset_id="CR400AF-2001",
        consist_slot=0,
        car_no=1,
        bogie_pos=0,
        axle_idx=0,
        probe_channel="IR",
        axle_temp_c=temp,
        ambient_c=20.0,
        speed_kmh=300.0,
        axle_load_kn=160.0,
        brake_state="RELEASED",
        station_seq=station,
        timestamp_s=ts,
        target_rise_c=22.0,
        rule_epoch=epoch,
    )


class TestHotboxSpikeGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate_policy = SpikeGatePolicy(
            active_rule_epoch=1,
            cutoff_ts=1_700_000_100,
            cutoff_station_seq=20,
            spike_threshold=4.0,
            damping_floor=0.15,
            excursion_scale=1.5,
        )
        self.intake_policy = ConsistIntakePolicy(
            cutoff_ts=1_700_000_100,
            cutoff_station_seq=20,
            active_rule_epoch=1,
        )
        self.rule = BaselineRuleSnapshot(rule_epoch=1)

    def test_stale_calibration_version_fence(self) -> None:
        old_policy = ConsistIntakePolicy(cutoff_ts=1_700_000_100, cutoff_station_seq=20, active_rule_epoch=0)
        batch = ingest_consist_batch("stale", [_sample("s1", 44.0, epoch=0)], old_policy)
        mat = project_consist_features(batch, BaselineRuleSnapshot(rule_epoch=0))
        gate = evaluate_shard_gate(mat, self.gate_policy)
        self.assertFalse(gate.accepted)
        self.assertTrue(gate.quarantined)
        self.assertEqual(gate.reason, "stale_rule_epoch")
        self.assertEqual(gate.damping_factor, 0.0)

    def test_future_shard_timestamp_gated(self) -> None:
        relaxed_intake = ConsistIntakePolicy(cutoff_ts=2_000_000_000, cutoff_station_seq=999, active_rule_epoch=1)
        batch = ingest_consist_batch("fut", [_sample("f1", 44.0, station=25, ts=1_700_000_050)], relaxed_intake)
        mat = project_consist_features(batch, self.rule)
        gate = evaluate_shard_gate(mat, self.gate_policy)
        self.assertFalse(gate.accepted)
        self.assertEqual(gate.reason, "future_window_leakage")

    def test_extreme_excursion_damping_no_overflow(self) -> None:
        damping, max_exc, spikes = compute_bounded_spike_damping([1.2, 5000.0, 1.0e8], self.gate_policy)
        self.assertTrue(math.isfinite(damping))
        self.assertGreaterEqual(damping, 0.15)
        self.assertLessEqual(damping, 1.0)
        self.assertEqual(spikes, 2)
        self.assertEqual(max_exc, 1.0e8)

    def test_sun_glint_spike_triggers_damped_pass(self) -> None:
        temps = [40.0 + i * 0.2 for i in range(18)] + [185.0]
        samples = [_sample(f"r{i}", t) for i, t in enumerate(temps)]
        batch = ingest_consist_batch("glint", samples, self.intake_policy)
        mat = project_consist_features(batch, self.rule)
        gate = evaluate_shard_gate(mat, self.gate_policy)
        self.assertTrue(gate.accepted)
        self.assertEqual(gate.reason, "glint_damped")
        self.assertLess(gate.damping_factor, 1.0)
        self.assertGreaterEqual(gate.damping_factor, 0.15)

    def test_scale_delta_zeros_quarantined_shard(self) -> None:
        delta = ShardThermalDelta("s1", 0, 4, 3, 0, (1000, 2000, 3000, 4000), 500, 100, 10, 5)
        old_policy = ConsistIntakePolicy(cutoff_ts=1_700_000_100, cutoff_station_seq=20, active_rule_epoch=0)
        batch = ingest_consist_batch("s1", [_sample("r1", 44.0, epoch=0)], old_policy)
        mat = project_consist_features(batch, BaselineRuleSnapshot(rule_epoch=0))
        gate = evaluate_shard_gate(mat, self.gate_policy)
        scaled = scale_delta_by_gate(delta, gate)
        self.assertEqual(scaled.grad_ticks, (0, 0, 0, 0))
        self.assertEqual(scaled.active_count, 0)

    def test_filter_stale_epoch_deltas_partitions_cleanly(self) -> None:
        d1 = ShardThermalDelta("a", 1, 4, 2, 0, (1, 1, 1, 1), 1, 1, 10, 5)
        d2 = ShardThermalDelta("b", 0, 4, 2, 0, (1, 1, 1, 1), 1, 1, 10, 5)
        acc, quar = filter_stale_epoch_deltas([d1, d2], active_rule_epoch=1)
        self.assertEqual([d.shard_id for d in acc], ["a"])
        self.assertEqual([d.shard_id for d in quar], ["b"])


if __name__ == "__main__":
    unittest.main()
