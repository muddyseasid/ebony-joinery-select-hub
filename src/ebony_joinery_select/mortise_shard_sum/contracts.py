"""Contracts for radix-bucketed pairwise Decimal shard merge and Top-K ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class JoineryWeightVector:
    """Four-axis joinery selection ranking weights."""

    w_hue: Decimal = Decimal("0.40")
    w_grain: Decimal = Decimal("0.25")
    w_moisture: Decimal = Decimal("0.20")
    w_density: Decimal = Decimal("0.15")

    def as_tuple(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        return (self.w_hue, self.w_grain, self.w_moisture, self.w_density)

    def to_dict(self) -> dict[str, str]:
        return {
            "w_hue": str(self.w_hue),
            "w_grain": str(self.w_grain),
            "w_moisture": str(self.w_moisture),
            "w_density": str(self.w_density),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JoineryWeightVector:
        return cls(
            w_hue=Decimal(str(data["w_hue"])),
            w_grain=Decimal(str(data["w_grain"])),
            w_moisture=Decimal(str(data["w_moisture"])),
            w_density=Decimal(str(data["w_density"])),
        )


@dataclass(frozen=True)
class ScoredTimberEntry:
    """Deterministic scored candidate timber stored inside a radix bucket."""

    canonical_key: tuple[str, str, int]
    yard_shard: str
    radix_bucket: int
    raw_utility: Decimal
    weighted_score: Decimal
    sample_weight: Decimal
    yard_weight: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "carving_zone": self.canonical_key[0],
            "timber_sku": self.canonical_key[1],
            "lot_seq": self.canonical_key[2],
            "yard_shard": self.yard_shard,
            "radix_bucket": self.radix_bucket,
            "raw_utility": str(self.raw_utility),
            "weighted_score": str(self.weighted_score),
            "sample_weight": str(self.sample_weight),
            "yard_weight": str(self.yard_weight),
        }


@dataclass(frozen=True)
class RadixShardPartial:
    """Associative and commutative partial reduction bucketed by canonical radix."""

    radix_buckets: int
    bucket_entries: dict[int, tuple[ScoredTimberEntry, ...]] = field(default_factory=dict)
    retracted_keys: frozenset[tuple[str, str, int]] = frozenset()


@dataclass(frozen=True)
class RankedTimberResult:
    """Final merged joinery ranking output with exact pairwise totals and Top-K."""

    top_k: tuple[ScoredTimberEntry, ...]
    total_weighted_score: Decimal
    total_sample_weight: Decimal
    mean_weighted_score: Decimal
    active_count: int
    retracted_count: int
    bucket_totals: dict[int, Decimal]
    aggregate_digest: str

    def top_k_keys(self) -> list[tuple[str, str, int]]:
        return [item.canonical_key for item in self.top_k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": [item.to_dict() for item in self.top_k],
            "total_weighted_score": str(self.total_weighted_score),
            "total_sample_weight": str(self.total_sample_weight),
            "mean_weighted_score": str(self.mean_weighted_score),
            "active_count": self.active_count,
            "retracted_count": self.retracted_count,
            "aggregate_digest": self.aggregate_digest,
        }


class RadixMergeError(ValueError):
    """Raised when merging incompatible radix shard partials."""
