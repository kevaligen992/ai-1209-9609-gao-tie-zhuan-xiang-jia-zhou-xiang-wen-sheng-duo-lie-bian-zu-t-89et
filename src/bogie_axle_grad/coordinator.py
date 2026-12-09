"""End-to-end orchestration across intake, zeroing, reduction, gating, and WAL ledger."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .axle_step_clipper import AxleStepConfig, apply_accumulated_gradient
from .bearing_heat_sum import (
    compute_shard_thermal_delta,
    fold_shard_delta,
)
from .bogie_pad_zeroer import BaselineRuleSnapshot, project_consist_features
from .bogie_parity_probe import (
    generate_synthetic_consist_samples,
    run_memory_and_latency_bench,
    verify_topology_parity,
)
from .consist_axle_feed import AxleTelemetrySample, ConsistIntakePolicy, ingest_consist_batch
from .depot_wal_ledger import DepotWalLedger, LedgerHeadSnapshot, OptimisticLockError
from .hotbox_spike_gate import SpikeGatePolicy, evaluate_shard_gate, scale_delta_by_gate


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load JSON configuration defaults from config/defaults.json or fallback values."""
    fallback: dict[str, Any] = {
        "initial_epoch": 1,
        "ambient_offset_c": 2.5,
        "temp_pivot_c": 42.0,
        "scale_floor": 1e-6,
        "clip_norm": 2.5,
        "lr_base": 0.05,
        "decay_rate": 0.02,
        "l2_penalty": 0.001,
        "spike_threshold": 6.5,
        "glint_damping_floor": 0.15,
        "cutoff_station_seq": 120,
        "sentinel_temps": [-999.0, -273.15, 999.9],
        "db_path": os.environ.get("BOGIE_DB_PATH", ":memory:"),
    }
    candidate = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if candidate.is_file():
        loaded = json.loads(candidate.read_text(encoding="utf-8"))
        fallback.update(loaded)
    if "BOGIE_DB_PATH" in os.environ and config_path is None:
        fallback["db_path"] = os.environ["BOGIE_DB_PATH"]
    return fallback


def sample_from_dict(raw: Mapping[str, Any], default_epoch: int = 1) -> AxleTelemetrySample:
    """Deserialize an AxleTelemetrySample from a JSON-compatible dictionary."""
    return AxleTelemetrySample(
        reading_id=str(raw["reading_id"]),
        trainset_id=str(raw["trainset_id"]),
        consist_slot=int(raw.get("consist_slot", 0)),
        car_no=int(raw.get("car_no", 1)),
        bogie_pos=int(raw.get("bogie_pos", 0)),
        axle_idx=int(raw.get("axle_idx", 0)),
        probe_channel=str(raw.get("probe_channel", "IR")),
        axle_temp_c=float(raw["axle_temp_c"]),
        ambient_c=float(raw.get("ambient_c", 20.0)),
        speed_kmh=float(raw.get("speed_kmh", 280.0)),
        axle_load_kn=float(raw.get("axle_load_kn", 160.0)),
        brake_state=str(raw.get("brake_state", "RELEASED")),
        station_seq=int(raw.get("station_seq", 1)),
        timestamp_s=int(raw.get("timestamp_s", 1_700_000_000)),
        target_rise_c=float(raw.get("target_rise_c", 14.0)),
        is_coupled=bool(raw.get("is_coupled", True)),
        is_padded=bool(raw.get("is_padded", False)),
        probe_status=str(raw.get("probe_status", "OK")),
        rule_epoch=int(raw.get("rule_epoch", default_epoch)),
    )


class BogieGradientCoordinator:
    """Coordinates intake, masking, gradient reduction, gating, and WAL persistence."""

    def __init__(
        self,
        db_path: str | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self.cfg = load_default_config(config_path)
        resolved_db = db_path if db_path is not None else str(self.cfg["db_path"])
        self.ledger = DepotWalLedger(db_path=resolved_db, feature_dim=4)
        initial_rule = BaselineRuleSnapshot(
            rule_epoch=int(self.cfg["initial_epoch"]),
            ambient_offset_c=float(self.cfg["ambient_offset_c"]),
            temp_pivot_c=float(self.cfg["temp_pivot_c"]),
            scale_floor=float(self.cfg["scale_floor"]),
        )
        initial_step = AxleStepConfig(
            lr_base=float(self.cfg["lr_base"]),
            decay_rate=float(self.cfg["decay_rate"]),
            clip_norm=float(self.cfg["clip_norm"]),
            l2_penalty=float(self.cfg["l2_penalty"]),
        )
        self.ledger.publish_rule_epoch(
            rule=initial_rule,
            step_config=initial_step,
            spike_threshold=float(self.cfg["spike_threshold"]),
            damping_floor=float(self.cfg["glint_damping_floor"]),
            initial_weights=(0.35, 0.20, 0.15, 0.05),
            initial_bias=1.2,
        )

    def close(self) -> None:
        self.ledger.close()

    def get_state_summary(self) -> dict[str, Any]:
        """Return serialized active rule, model state, and shard counts."""
        head = self.ledger.get_head_snapshot()
        return {
            "active_epoch": head.active_epoch,
            "lock_rev": head.lock_rev,
            "journal_mode": head.journal_mode,
            "weights": list(head.model_state.weights),
            "bias": round(head.model_state.bias, 8),
            "step_index": head.model_state.step_index,
            "active_samples": head.model_state.active_samples,
            "mean_gradients": [round(v, 8) for v in head.accumulator.mean_gradients()],
            "committed_shards": head.committed_count,
            "retracted_shards": head.retracted_count,
            "quarantined_shards": head.quarantined_count,
        }

    def ingest_and_commit_shard(
        self,
        shard_id: str,
        samples: Sequence[AxleTelemetrySample],
        idempotency_key: str,
        cutoff_ts: int = 2_000_000_000,
        cutoff_station_seq: int | None = None,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Run full consist shard processing and commit atomically into WAL ledger."""
        head = self.ledger.get_head_snapshot()
        req_payload = json.dumps(
            {
                "shard_id": shard_id,
                "active_epoch": head.active_epoch,
                "samples": [asdict(s) for s in samples],
            },
            sort_keys=True,
        )
        req_digest = hashlib.sha256(req_payload.encode("utf-8")).hexdigest()
        existing = self.ledger.lookup_idempotent_receipt(idempotency_key, req_digest)
        if existing is not None:
            return {
                "commit": asdict(existing),
                "gate": {"shard_id": shard_id, "accepted": True, "reason": "idempotent_replay"},
                "step": {"applied": False, "reason": "idempotent_replay"},
                "active_count": 0,
                "masked_count": 0,
                "future_leaked_count": 0,
                "epoch_rejected_count": 0,
            }

        lock_rev = head.lock_rev if expected_lock_rev is None else expected_lock_rev
        station_cap = (
            int(self.cfg["cutoff_station_seq"])
            if cutoff_station_seq is None
            else cutoff_station_seq
        )
        intake_policy = ConsistIntakePolicy(
            cutoff_ts=cutoff_ts,
            cutoff_station_seq=station_cap,
            active_rule_epoch=head.active_epoch,
            sentinel_temps=tuple(float(v) for v in self.cfg["sentinel_temps"]),
        )
        batch = ingest_consist_batch(shard_id, samples, intake_policy, enforce_epoch=True)
        matrix = project_consist_features(batch, head.rule)
        gate_policy = SpikeGatePolicy(
            active_rule_epoch=head.active_epoch,
            cutoff_ts=cutoff_ts,
            cutoff_station_seq=station_cap,
            spike_threshold=head.spike_threshold,
            damping_floor=head.damping_floor,
        )
        gate = evaluate_shard_gate(matrix, gate_policy)
        raw_delta = compute_shard_thermal_delta(
            matrix,
            weights=head.model_state.weights,
            bias=head.model_state.bias,
        )
        gated_delta = scale_delta_by_gate(raw_delta, gate)
        next_acc = fold_shard_delta(head.accumulator, gated_delta)
        next_model, step_receipt = apply_accumulated_gradient(
            head.model_state, next_acc, head.step_config
        )
        commit_receipt = self.ledger.commit_shard_delta(
            delta=gated_delta,
            next_model_state=next_model,
            idempotency_key=idempotency_key,
            expected_lock_rev=lock_rev,
            request_digest=req_digest,
        )
        return {
            "commit": asdict(commit_receipt),
            "gate": asdict(gate),
            "step": asdict(step_receipt),
            "active_count": batch.active_count,
            "masked_count": batch.masked_count,
            "future_leaked_count": batch.future_leaked_count,
            "epoch_rejected_count": batch.epoch_rejected_count,
        }

    def publish_epoch(
        self,
        new_epoch: int,
        ambient_offset_c: float = 3.0,
        clip_norm: float = 2.0,
    ) -> LedgerHeadSnapshot:
        """Activate a newer baseline rule epoch with a clean checkpoint."""
        head = self.ledger.get_head_snapshot()
        rule = BaselineRuleSnapshot(
            rule_epoch=new_epoch,
            ambient_offset_c=ambient_offset_c,
            temp_pivot_c=head.rule.temp_pivot_c,
            scale_floor=head.rule.scale_floor,
        )
        step_cfg = AxleStepConfig(
            lr_base=head.step_config.lr_base,
            decay_rate=head.step_config.decay_rate,
            clip_norm=clip_norm,
            l2_penalty=head.step_config.l2_penalty,
        )
        return self.ledger.publish_rule_epoch(
            rule=rule,
            step_config=step_cfg,
            spike_threshold=head.spike_threshold,
            damping_floor=head.damping_floor,
            initial_weights=head.model_state.weights,
            initial_bias=head.model_state.bias,
        )

    def retract_shard(self, shard_id: str, expected_lock_rev: int | None = None) -> dict[str, Any]:
        head = self.ledger.get_head_snapshot()
        rev = head.lock_rev if expected_lock_rev is None else expected_lock_rev
        return asdict(self.ledger.retract_shard(shard_id, rev))

    def rollback_epoch(self, target_epoch: int, expected_lock_rev: int | None = None) -> dict[str, Any]:
        head = self.ledger.get_head_snapshot()
        rev = head.lock_rev if expected_lock_rev is None else expected_lock_rev
        return asdict(self.ledger.rollback_to_epoch(target_epoch, rev))

    def run_demo_workflow(self) -> dict[str, Any]:
        """Run an end-to-end multi-consist workflow with masking, gating, and rollback."""
        s_ep1 = generate_synthetic_consist_samples(24, seed=11, include_masked=True, rule_epoch=1)
        res_a = self.ingest_and_commit_shard("CR400AF-2001:s0", s_ep1[:12], "idem-demo-a")
        res_b = self.ingest_and_commit_shard("CR400BF-5032:s1", s_ep1[12:], "idem-demo-b")
        idem_dup = self.ingest_and_commit_shard("CR400BF-5032:s1", s_ep1[12:], "idem-demo-b")
        retract_res = self.retract_shard("CR400BF-5032:s1")
        self.publish_epoch(new_epoch=2, ambient_offset_c=3.2)
        s_ep2 = generate_synthetic_consist_samples(12, seed=29, include_masked=True, rule_epoch=2)
        res_ep2 = self.ingest_and_commit_shard("CR400AF-2088:s2", s_ep2, "idem-demo-ep2")
        rb_res = self.rollback_epoch(target_epoch=1)
        return {
            "status": "ok",
            "shard_a": res_a["commit"],
            "shard_b": res_b["commit"],
            "idempotent_replay_dedup": idem_dup["commit"]["deduplicated"],
            "retracted": retract_res,
            "epoch2_commit": res_ep2["commit"],
            "rollback": rb_res,
            "final_state": self.get_state_summary(),
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Execute adversarial fault replay covering parity, locking, and isolation."""
        head = self.ledger.get_head_snapshot()
        policy = ConsistIntakePolicy(
            cutoff_ts=1_750_000_000,
            cutoff_station_seq=120,
            active_rule_epoch=head.active_epoch,
        )
        samples = generate_synthetic_consist_samples(36, seed=77, include_masked=True, rule_epoch=head.active_epoch)
        parity = verify_topology_parity(samples, policy, head.rule, head.step_config)

        lock_conflict_caught = False
        try:
            self.ingest_and_commit_shard(
                "CR400AF-fault:lock", samples[:8], "idem-fault-lock", expected_lock_rev=99999
            )
        except OptimisticLockError:
            lock_conflict_caught = True

        bench_small = run_memory_and_latency_bench(num_items=200, batch_size=25)
        return {
            "status": "ok" if parity.all_equivalent and lock_conflict_caught else "degraded",
            "parity": {
                "all_equivalent": parity.all_equivalent,
                "max_weight_diff": parity.max_weight_diff,
                "max_grad_diff": parity.max_grad_diff,
                "padded_max_diff": parity.padded_max_diff,
                "active_count": parity.active_count,
                "masked_count": parity.masked_count,
            },
            "optimistic_lock_conflict_caught": lock_conflict_caught,
            "bench_sample": asdict(bench_small),
        }
