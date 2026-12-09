"""Trainset axle-box intake, masking, and causal window slicing package."""

from .contracts import (
    AxleTelemetrySample,
    ConsistIntakePolicy,
    ConsistSliceBatch,
    MaskedAxleFrame,
)
from .service import (
    canonical_sample_key,
    evaluate_probe_mask,
    ingest_consist_batch,
    partition_into_micro_batches,
    slice_by_trainset_shard,
)

__all__ = [
    "AxleTelemetrySample",
    "ConsistIntakePolicy",
    "ConsistSliceBatch",
    "MaskedAxleFrame",
    "canonical_sample_key",
    "evaluate_probe_mask",
    "ingest_consist_batch",
    "partition_into_micro_batches",
    "slice_by_trainset_shard",
]
