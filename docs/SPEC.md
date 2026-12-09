# System Specification — bogie_axle_grad

## 1. Domain Model & Telemetry Record

Each incoming axle-box sensor sample belongs to an EMU consist (`trainset_id`, `consist_slot`, `car_no`, `bogie_pos`, `axle_idx`) and carries:

- `probe_channel`: `"IR"` (wayside infrared hotbox detector) or `"PT100"` (on-board bearing housing RTD).
- `axle_temp_c`: Measured bearing temperature in Celsius.
- `ambient_c`: Trackside ambient air temperature in Celsius.
- `speed_kmh`: Instantaneous trainset velocity (`km/h`).
- `axle_load_kn`: Static/dynamic axle load (`kN`).
- `brake_state`: `"RELEASED"`, `"DYNAMIC"`, or `"FRICTION"` (disc/tread braking raises transient housing heat).
- `station_seq` and `timestamp_s`: Trackside wayside detector sequence and epoch timestamp.
- `is_coupled`, `is_padded`, `probe_status`: Coupling and sensor health indicators.
- `rule_epoch`: Active depot thermal baseline rule version tag.

## 2. Numerical & Masking Invariants

1. **Zero-Contribution Masking**: Uncoupled cars (`is_coupled=False`), padding slots (`is_padded=True`), offline/open-circuit probes, and out-of-range sentinel readings (`-999.0`, `NaN`, `Inf`, `< -60 C`, `> 250 C`) must produce zero feature vector entries, zero gradient deltas, and zero impact on group means, variances, or active sample counts.
2. **Causal Station & Time Cutoff**: Samples with `timestamp_s > cutoff_ts` or `station_seq > cutoff_station_seq` are quarantined prior to baseline normalization and gradient reduction.
3. **Topology Parity**: Single-record sequential updates, micro-batches of arbitrary size, full-batch ingestion, randomly shuffled sequences, and multi-consist shard merges must yield matching accumulated gradients and model weights within floating-point conversion tolerance (`<= 1e-12`).
4. **Numeric Stability**: Large baseline thermal offsets, constant-temperature bogies, empty active sets, and extreme hotbox excursion scores must never yield `NaN`, `Inf`, or division-by-zero errors.

## 3. Depot WAL Ledger & HTTP API Contracts

### Persistence Rules
- SQLite runs in `WAL` mode (`PRAGMA journal_mode=WAL`) with `BEGIN IMMEDIATE` write transactions.
- Shard commits require `(shard_id, idempotency_key, expected_lock_rev, rule_epoch)`.
- Replaying the same `idempotency_key` with matching payload digest returns the prior commit receipt without re-applying gradients; mismatching payload digests are rejected.
- Version rollbacks restore the target epoch's clean checkpoint and mark commits from superseded epochs as `QUARANTINED`.

### HTTP Endpoints (`ThreadingHTTPServer`)
- `GET /healthz`: Liveness and active epoch/lock status.
- `GET /routes`: Registered API route catalog.
- `GET /api/v1/ledger/state`: Current active baseline rule, weights, step index, and shard counts.
- `POST /api/v1/consists/ingest`: Validate, mask, reduce, gate, and commit a consist shard batch.
- `POST /api/v1/shards/retract`: Retract a committed shard with optimistic lock verification.
- `POST /api/v1/rules/rollback`: Roll back active baseline rule epoch and isolate stale shard states.
- `POST /api/v1/parity/verify`: Run multi-topology parity verification on supplied or synthetic consist readings.
