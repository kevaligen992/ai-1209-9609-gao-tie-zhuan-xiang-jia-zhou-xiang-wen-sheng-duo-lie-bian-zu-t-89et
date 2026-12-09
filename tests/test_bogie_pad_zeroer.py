"""Unit tests for bogie_pad_zeroer ambient-delta scaling and guards."""

import math
import unittest

from bogie_axle_grad.bogie_pad_zeroer import (
    BaselineRuleSnapshot,
    compute_bounded_excursion_weights,
    compute_thermal_moments,
    merge_thermal_moments,
    project_consist_features,
)
from bogie_axle_grad.consist_axle_feed import (
    AxleTelemetrySample,
    ConsistIntakePolicy,
    ingest_consist_batch,
)


def _sample(
    rid: str,
    axle_temp_c: float,
    ambient_c: float = 20.0,
    is_coupled: bool = True,
    is_padded: bool = False,
) -> AxleTelemetrySample:
    return AxleTelemetrySample(
        reading_id=rid,
        trainset_id="CR400AF-2001",
        consist_slot=0,
        car_no=1,
        bogie_pos=0,
        axle_idx=0,
        probe_channel="PT100",
        axle_temp_c=axle_temp_c,
        ambient_c=ambient_c,
        speed_kmh=280.0,
        axle_load_kn=160.0,
        brake_state="DYNAMIC",
        station_seq=5,
        timestamp_s=1_700_000_005,
        target_rise_c=15.0,
        is_coupled=is_coupled,
        is_padded=is_padded,
        probe_status="OK",
        rule_epoch=1,
    )


class TestBogiePadZeroer(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = ConsistIntakePolicy(cutoff_ts=2_000_000_000, cutoff_station_seq=50)
        self.rule = BaselineRuleSnapshot(rule_epoch=1, ambient_offset_c=2.5, temp_pivot_c=30.0)

    def test_large_offset_variance_stability(self) -> None:
        offset = 10_000_000.0
        wide_policy = ConsistIntakePolicy(
            cutoff_ts=2_000_000_000,
            cutoff_station_seq=50,
            max_temp_c=2.0e7,
        )
        samples = [
            _sample("r1", axle_temp_c=offset + 22.5, ambient_c=0.0),
            _sample("r2", axle_temp_c=offset + 24.5, ambient_c=0.0),
            _sample("r3", axle_temp_c=offset + 26.5, ambient_c=0.0),
        ]
        batch = ingest_consist_batch("offset", samples, wide_policy)
        moments = compute_thermal_moments(batch.frames, self.rule)
        self.assertAlmostEqual(moments.mean_delta_c, offset + 22.0, places=4)
        self.assertAlmostEqual(moments.variance_c2, 8.0 / 3.0, places=9)
        self.assertAlmostEqual(moments.std_delta_c, math.sqrt(8.0 / 3.0), places=9)

    def test_zero_variance_and_empty_bucket_guard(self) -> None:
        flat_samples = [_sample("f1", 45.0), _sample("f2", 45.0), _sample("f3", 45.0)]
        flat_batch = ingest_consist_batch("flat", flat_samples, self.policy)
        flat_mat = project_consist_features(flat_batch, self.rule)
        self.assertTrue(flat_mat.moment_state.flat_temp_guarded)
        self.assertEqual([r.z_delta_c for r in flat_mat.rows], [0.0, 0.0, 0.0])

        empty_samples = [_sample("p1", 120.0, is_padded=True), _sample("p2", 140.0, is_coupled=False)]
        empty_batch = ingest_consist_batch("empty", empty_samples, self.policy)
        empty_mat = project_consist_features(empty_batch, self.rule)
        self.assertTrue(empty_mat.moment_state.flat_temp_guarded)
        self.assertEqual(empty_mat.active_count, 0)
        for row in empty_mat.rows:
            self.assertEqual(row.features, (0.0, 0.0, 0.0, 0.0))

    def test_masked_slots_have_zero_contribution_to_moments(self) -> None:
        active_only = [_sample("a1", 40.0), _sample("a2", 46.0), _sample("a3", 52.0)]
        with_masked = active_only + [
            _sample("m1", 210.0, is_coupled=False),
            _sample("m2", -999.0, is_padded=True),
        ]
        b_clean = ingest_consist_batch("clean", active_only, self.policy)
        b_masked = ingest_consist_batch("masked", with_masked, self.policy)
        m_clean = compute_thermal_moments(b_clean.frames, self.rule)
        m_masked = compute_thermal_moments(b_masked.frames, self.rule)
        self.assertEqual(m_clean.active_count, m_masked.active_count)
        self.assertAlmostEqual(m_clean.mean_delta_c, m_masked.mean_delta_c, places=12)
        self.assertAlmostEqual(m_clean.std_delta_c, m_masked.std_delta_c, places=12)

    def test_extreme_excursion_weights_no_overflow_or_underflow(self) -> None:
        huge = compute_bounded_excursion_weights([950.0, 952.0, 949.0, 1200.0], [True, True, True, False])
        self.assertTrue(all(math.isfinite(v) for v in huge))
        self.assertEqual(huge[3], 0.0)
        self.assertAlmostEqual(sum(huge), 1.0, places=12)

        tiny = compute_bounded_excursion_weights([-950.0, -952.0, -951.0], [True, True, True])
        self.assertTrue(all(math.isfinite(v) for v in tiny))
        self.assertAlmostEqual(sum(tiny), 1.0, places=12)

    def test_merge_moments_matches_global_computation(self) -> None:
        samples = [_sample(f"r{i}", 38.0 + i * 1.7) for i in range(9)]
        b_all = ingest_consist_batch("all", samples, self.policy)
        b_p1 = ingest_consist_batch("p1", samples[:4], self.policy)
        b_p2 = ingest_consist_batch("p2", samples[4:], self.policy)

        m_all = compute_thermal_moments(b_all.frames, self.rule)
        m_merged = merge_thermal_moments([
            compute_thermal_moments(b_p1.frames, self.rule),
            compute_thermal_moments(b_p2.frames, self.rule),
        ])
        self.assertEqual(m_merged.active_count, m_all.active_count)
        self.assertAlmostEqual(m_merged.mean_delta_c, m_all.mean_delta_c, places=12)
        self.assertAlmostEqual(m_merged.std_delta_c, m_all.std_delta_c, places=12)

    def test_epoch_mismatch_between_batch_and_rule_raises(self) -> None:
        batch = ingest_consist_batch("ep", [_sample("r1", 44.0)], self.policy)
        wrong_rule = BaselineRuleSnapshot(rule_epoch=2)
        with self.assertRaises(ValueError):
            project_consist_features(batch, wrong_rule)


if __name__ == "__main__":
    unittest.main()
