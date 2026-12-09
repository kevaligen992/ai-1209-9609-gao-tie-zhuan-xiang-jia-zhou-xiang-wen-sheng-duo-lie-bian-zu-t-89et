# Architecture & Design — bogie_axle_grad

## 1. Module Dependency DAG

The codebase separates ingestion, masking, deterministic reduction, parameter stepping, spike gating, WAL persistence, and parity verification into seven isolated subpackages under `src/bogie_axle_grad/`:

1. `consist_axle_feed`: Root ingestion package. Assigns canonical sort keys, evaluates coupling/sentinel masks, enforces causal station/timestamp cutoffs, and slices batches into consist windows.
2. `bogie_pad_zeroer`: Depends on `consist_axle_feed.contracts`. Computes ambient-adjusted thermal rise features while keeping masked records at exact zero, uses shifted-pivot moment accumulation to prevent offset cancellation, and applies max-shifted exponential normalization for excursion weights.
3. `bearing_heat_sum`: Depends on `consist_axle_feed.contracts` and `bogie_pad_zeroer.contracts`. Accumulates per-sample thermal gradients in exact fixed-point integer ticks so addition across shards and arbitrary batch permutations is strictly associative and commutative in constant memory per feature dimension.
4. `axle_step_clipper`: Depends on `bearing_heat_sum.contracts`. Averages active gradients strictly by `active_count`, enforces L2 gradient norm clipping, applies step-decayed updates, and verifies epoch alignment before mutating model state.
5. `hotbox_spike_gate`: Depends on `consist_axle_feed.contracts`, `bogie_pad_zeroer.contracts`, `bearing_heat_sum.contracts`, and `axle_step_clipper.contracts`. Gates sun-glint IR outliers with bounded excursion damping and blocks shards tagged with outdated baseline epochs or future timestamps.
6. `depot_wal_ledger`: Depends on contracts from `consist_axle_feed`, `bearing_heat_sum`, `axle_step_clipper`, and `hotbox_spike_gate`. Persists baseline rules, checkpoints, shard deltas, and retraction audits in SQLite WAL using `BEGIN IMMEDIATE` optimistic locks, idempotency keys, and epoch rollback isolation.
7. `bogie_parity_probe`: Top-level verification package importing public facades of the lower six modules. Evaluates single-record, micro-batch, full-batch, shuffled, and multi-shard equivalence plus `tracemalloc` memory scaling.

Cross-package imports strictly reference `__init__.py`, `contracts.py`, or `service.py`.

## 2. State & Version Propagation Across Modules

`depot_wal_ledger` publishes and tracks the active `BaselineRuleSnapshot` (`rule_epoch`, offsets, clip thresholds, and decay rates). That snapshot governs feature scaling in `bogie_pad_zeroer`, gradient accumulation epochs in `bearing_heat_sum`, step updates in `axle_step_clipper`, and fence checks in `hotbox_spike_gate`. When a depot operator rolls back to an earlier `rule_epoch`, `depot_wal_ledger` restores the clean checkpoint for that epoch, quarantines shard deltas committed under newer epochs, and increments `lock_rev` so any in-flight stale workers fail optimistic lock verification cleanly.
