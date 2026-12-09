"""Multi-consist parity verifier and tracemalloc linear-memory probe."""

from .contracts import BenchProbeReport, ParityProbeReport, TopologyOutcome
from .service import (
    generate_synthetic_consist_samples,
    run_memory_and_latency_bench,
    verify_topology_parity,
)

__all__ = [
    "BenchProbeReport",
    "ParityProbeReport",
    "TopologyOutcome",
    "generate_synthetic_consist_samples",
    "run_memory_and_latency_bench",
    "verify_topology_parity",
]
