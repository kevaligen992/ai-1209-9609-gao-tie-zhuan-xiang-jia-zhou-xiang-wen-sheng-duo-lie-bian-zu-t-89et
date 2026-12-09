"""Public contracts for multi-consist numerical parity and memory probes."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TopologyOutcome:
    """Final parameter and gradient summary for one execution topology."""

    topology_name: str
    active_count: int
    masked_count: int
    grad_ticks: tuple[int, ...]
    weights: tuple[float, ...]
    bias: float


@dataclass(frozen=True, slots=True)
class ParityProbeReport:
    """Comparison summary across single, micro-batch, full, shuffled, and sharded runs."""

    active_count: int
    masked_count: int
    max_weight_diff: float
    max_bias_diff: float
    max_grad_diff: float
    padded_max_diff: float
    all_equivalent: bool
    outcomes: tuple[TopologyOutcome, ...]


@dataclass(frozen=True, slots=True)
class BenchProbeReport:
    """Throughput, latency, and tracemalloc memory profile for linear scaling."""

    num_items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    peak_bytes_per_item: float
    active_processed: int
    masked_skipped: int
