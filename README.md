> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# bogie_axle_grad

High-speed EMU multi-consist bogie axle-box thermal gradient reduction, missing-probe masking, and baseline ledger system built solely on the Python 3.11 standard library.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m bogie_axle_grad.cli demo
PYTHONPATH=src python3 -m bogie_axle_grad.cli bench --items 400
PYTHONPATH=src python3 -m bogie_axle_grad.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m bogie_axle_grad.cli serve --host 0.0.0.0 --port 8000
```

## Subpackages

- `consist_axle_feed`: Trainset consist ingestion, causal station cutoff, uncoupled-car masking, and micro-batch windowing.
- `bogie_pad_zeroer`: Ambient-delta feature projection, masked zero-contribution isolation, and flat-temperature standardization guards.
- `bearing_heat_sum`: Order-invariant cross-consist thermal gradient accumulation and shard retraction deltas.
- `axle_step_clipper`: Norm-clipped bearing-wear parameter updates, step decay scheduling, and epoch isolation.
- `hotbox_spike_gate`: Sun-glint reflection spike damping, extreme excursion gating, and stale baseline epoch fencing.
- `depot_wal_ledger`: SQLite WAL depot ledger with optimistic locking, idempotent shard commit, retraction, and epoch rollback.
- `bogie_parity_probe`: Multi-topology parity verification and `tracemalloc` linear-memory benchmarking.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18368` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18368/healthz
docker compose down --remove-orphans -v
```
