"""Public API for radix-bucketed pairwise Decimal merge and Top-K ranking."""

from .contracts import (
    JoineryWeightVector,
    RadixMergeError,
    RadixShardPartial,
    RankedTimberResult,
    ScoredTimberEntry,
)
from .service import (
    MortiseShardReducer,
    compute_radix_bucket,
    pairwise_decimal_sum,
    score_timber_feature,
)

__all__ = [
    "JoineryWeightVector",
    "MortiseShardReducer",
    "RadixMergeError",
    "RadixShardPartial",
    "RankedTimberResult",
    "ScoredTimberEntry",
    "compute_radix_bucket",
    "pairwise_decimal_sum",
    "score_timber_feature",
]
