"""Unit tests for bogie_parity_probe topology equivalence and memory probe."""

import unittest

from bogie_axle_grad.axle_step_clipper import AxleStepConfig
from bogie_axle_grad.bogie_pad_zeroer import BaselineRuleSnapshot
from bogie_axle_grad.bogie_parity_probe import (
    generate_synthetic_consist_samples,
    run_memory_and_latency_bench,
    verify_topology_parity,
)
from bogie_axle_grad.consist_axle_feed import AxleTelemetrySample, ConsistIntakePolicy


class TestBogieParityProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = ConsistIntakePolicy(
            cutoff_ts=2_000_000_000,
            cutoff_station_seq=200,
            active_rule_epoch=1,
        )
        self.rule = BaselineRuleSnapshot(rule_epoch=1)
        self.step_cfg = AxleStepConfig()

    def test_single_micro_full_shuffle_shard_exact_parity(self) -> None:
        samples = generate_synthetic_consist_samples(36, seed=13, include_masked=True)
        report = verify_topology_parity(samples, self.policy, self.rule, self.step_cfg, seed=5)
        self.assertTrue(report.all_equivalent)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)
        self.assertLessEqual(report.max_grad_diff, 1e-12)
        self.assertEqual(len(report.outcomes), 5)

    def test_padded_vs_unpadded_zero_contribution(self) -> None:
        base_samples = generate_synthetic_consist_samples(18, seed=21, include_masked=False)
        extra_padded = (
            AxleTelemetrySample(
                reading_id="PAD-999",
                trainset_id="CR400AF-2001",
                consist_slot=1,
                car_no=8,
                bogie_pos=1,
                axle_idx=1,
                probe_channel="IR",
                axle_temp_c=195.0,
                ambient_c=10.0,
                speed_kmh=350.0,
                axle_load_kn=180.0,
                brake_state="FRICTION",
                station_seq=12,
                timestamp_s=1_700_000_010,
                target_rise_c=150.0,
                is_coupled=False,
                is_padded=True,
                probe_status="PADDING",
                rule_epoch=1,
            ),
        )
        report = verify_topology_parity(
            base_samples + extra_padded, self.policy, self.rule, self.step_cfg
        )
        self.assertTrue(report.all_equivalent)
        self.assertLessEqual(report.padded_max_diff, 1e-12)
        self.assertEqual(report.masked_count, 1)

    def test_permutation_invariance_across_multiple_seeds(self) -> None:
        samples = generate_synthetic_consist_samples(28, seed=99, include_masked=True)
        r1 = verify_topology_parity(samples, self.policy, self.rule, self.step_cfg, seed=101)
        r2 = verify_topology_parity(samples, self.policy, self.rule, self.step_cfg, seed=202)
        self.assertEqual(r1.outcomes[3].grad_ticks, r2.outcomes[3].grad_ticks)
        self.assertEqual(r1.outcomes[4].weights, r2.outcomes[4].weights)

    def test_linear_memory_footprint_probe(self) -> None:
        small = run_memory_and_latency_bench(num_items=80, batch_size=16)
        medium = run_memory_and_latency_bench(num_items=240, batch_size=16)
        self.assertGreater(small.items_per_sec, 0.0)
        self.assertGreater(medium.active_processed, small.active_processed)
        self.assertLess(medium.peak_memory_kib, small.peak_memory_kib * 3.5 + 64.0)

    def test_synthetic_generator_includes_masked_and_active(self) -> None:
        samples = generate_synthetic_consist_samples(40, seed=7, include_masked=True)
        self.assertEqual(len(samples), 40)
        self.assertTrue(any(s.is_padded for s in samples))
        self.assertTrue(any(not s.is_coupled for s in samples))
        self.assertTrue(any(s.is_coupled and not s.is_padded and s.probe_status == "OK" for s in samples))

    def test_bench_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_memory_and_latency_bench(num_items=0, batch_size=8)
        with self.assertRaises(ValueError):
            run_memory_and_latency_bench(num_items=20, batch_size=0)


if __name__ == "__main__":
    unittest.main()
