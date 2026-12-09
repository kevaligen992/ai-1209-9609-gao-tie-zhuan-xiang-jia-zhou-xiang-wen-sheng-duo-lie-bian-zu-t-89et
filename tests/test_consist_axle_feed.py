"""Unit tests for consist_axle_feed intake, masking, and causal cutoffs."""

import math
import unittest

from bogie_axle_grad.consist_axle_feed import (
    AxleTelemetrySample,
    ConsistIntakePolicy,
    ingest_consist_batch,
    partition_into_micro_batches,
    slice_by_trainset_shard,
)


def _make_sample(
    reading_id: str,
    trainset_id: str = "CR400AF-2001",
    consist_slot: int = 0,
    car_no: int = 1,
    axle_temp_c: float = 44.0,
    ambient_c: float = 20.0,
    station_seq: int = 10,
    timestamp_s: int = 1_700_000_010,
    is_coupled: bool = True,
    is_padded: bool = False,
    probe_status: str = "OK",
    rule_epoch: int = 1,
) -> AxleTelemetrySample:
    return AxleTelemetrySample(
        reading_id=reading_id,
        trainset_id=trainset_id,
        consist_slot=consist_slot,
        car_no=car_no,
        bogie_pos=0,
        axle_idx=0,
        probe_channel="IR",
        axle_temp_c=axle_temp_c,
        ambient_c=ambient_c,
        speed_kmh=300.0,
        axle_load_kn=160.0,
        brake_state="RELEASED",
        station_seq=station_seq,
        timestamp_s=timestamp_s,
        target_rise_c=24.0,
        is_coupled=is_coupled,
        is_padded=is_padded,
        probe_status=probe_status,
        rule_epoch=rule_epoch,
    )


class TestConsistAxleFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = ConsistIntakePolicy(
            cutoff_ts=1_700_000_100,
            cutoff_station_seq=20,
            active_rule_epoch=1,
        )

    def test_uncoupled_car_and_padding_mask_zero_weight(self) -> None:
        samples = [
            _make_sample("r1", car_no=1),
            _make_sample("r2", car_no=2, is_coupled=False, axle_temp_c=150.0),
            _make_sample("r3", car_no=3, is_padded=True, axle_temp_c=160.0),
            _make_sample("r4", car_no=4, probe_status="OPEN_CIRCUIT"),
        ]
        batch = ingest_consist_batch("sh1", samples, self.policy)
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.masked_count, 3)
        by_id = {f.sample.reading_id: f for f in batch.frames}
        self.assertEqual(by_id["r1"].mask_weight, 1.0)
        self.assertEqual(by_id["r2"].mask_weight, 0.0)
        self.assertEqual(by_id["r2"].mask_reason, "uncoupled_car")
        self.assertEqual(by_id["r3"].mask_weight, 0.0)
        self.assertEqual(by_id["r3"].mask_reason, "padded_slot")
        self.assertFalse(by_id["r4"].active)

    def test_missing_probe_sentinels_and_nonfinite_zeroed(self) -> None:
        samples = [
            _make_sample("ok", axle_temp_c=48.0),
            _make_sample("sent1", axle_temp_c=-999.0),
            _make_sample("sent2", axle_temp_c=999.9),
            _make_sample("nan1", axle_temp_c=math.nan),
            _make_sample("inf1", axle_temp_c=math.inf),
            _make_sample("amb_sent", ambient_c=-273.15),
        ]
        batch = ingest_consist_batch("sh2", samples, self.policy)
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.masked_count, 5)

    def test_future_station_and_timestamp_cutoff_quarantine(self) -> None:
        samples = [
            _make_sample("valid", station_seq=20, timestamp_s=1_700_000_100),
            _make_sample("future_ts", station_seq=18, timestamp_s=1_700_000_101),
            _make_sample("future_st", station_seq=21, timestamp_s=1_700_000_050),
        ]
        batch = ingest_consist_batch("sh3", samples, self.policy)
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.future_leaked_count, 2)
        q_ids = {s.reading_id for s in batch.future_quarantined}
        self.assertEqual(q_ids, {"future_ts", "future_st"})

    def test_stale_epoch_readings_rejected(self) -> None:
        samples = [
            _make_sample("cur", rule_epoch=1),
            _make_sample("old", rule_epoch=0),
            _make_sample("next", rule_epoch=2),
        ]
        batch = ingest_consist_batch("sh4", samples, self.policy, enforce_epoch=True)
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.epoch_rejected_count, 2)

    def test_canonical_sorting_invariant_under_shuffle(self) -> None:
        s1 = _make_sample("a", car_no=3)
        s2 = _make_sample("b", car_no=1)
        s3 = _make_sample("c", car_no=2)
        b_fwd = ingest_consist_batch("s", [s1, s2, s3], self.policy)
        b_rev = ingest_consist_batch("s", [s3, s2, s1], self.policy)
        self.assertEqual(
            [f.sample.reading_id for f in b_fwd.frames],
            ["b", "c", "a"],
        )
        self.assertEqual(b_fwd.frames, b_rev.frames)

    def test_micro_batch_partition_and_trainset_sharding(self) -> None:
        samples = [
            _make_sample("r1", trainset_id="CR400BF-5032", consist_slot=1, car_no=2),
            _make_sample("r2", trainset_id="CR400AF-2001", consist_slot=0, car_no=1),
            _make_sample("r3", trainset_id="CR400AF-2001", consist_slot=0, car_no=2),
            _make_sample("r4", trainset_id="CR400AF-2001", consist_slot=0, car_no=3),
        ]
        shards = slice_by_trainset_shard(samples, self.policy)
        self.assertEqual(len(shards), 2)
        self.assertEqual(shards[0].shard_id, "CR400AF-2001:slot0")
        chunks = partition_into_micro_batches(shards[0], micro_size=2)
        self.assertEqual([c.active_count for c in chunks], [2, 1])


if __name__ == "__main__":
    unittest.main()
