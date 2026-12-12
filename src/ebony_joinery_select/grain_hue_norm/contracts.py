"""Contracts for IQR-midpoint anchored timber feature normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class FeatureAnchorStat:
    """Exact IQR-midpoint anchor and scale for a single timber measurement."""

    feature_name: str
    q25: Decimal
    q75: Decimal
    iqr_midpoint: Decimal
    scale: Decimal
    zero_variance: bool
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "q25": str(self.q25),
            "q75": str(self.q75),
            "iqr_midpoint": str(self.iqr_midpoint),
            "scale": str(self.scale),
            "zero_variance": self.zero_variance,
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureAnchorStat:
        return cls(
            feature_name=str(data["feature_name"]),
            q25=Decimal(str(data["q25"])),
            q75=Decimal(str(data["q75"])),
            iqr_midpoint=Decimal(str(data["iqr_midpoint"])),
            scale=Decimal(str(data["scale"])),
            zero_variance=bool(data["zero_variance"]),
            sample_count=int(data["sample_count"]),
        )


@dataclass(frozen=True)
class ZoneNormProfile:
    """Version-fenced normalization profile for a carving zone."""

    carving_zone: str
    epoch_generation: int
    is_empty: bool
    stats: dict[str, FeatureAnchorStat] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "carving_zone": self.carving_zone,
            "epoch_generation": self.epoch_generation,
            "is_empty": self.is_empty,
            "stats": {k: v.to_dict() for k, v in sorted(self.stats.items())},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZoneNormProfile:
        raw_stats = data.get("stats", {})
        return cls(
            carving_zone=str(data["carving_zone"]),
            epoch_generation=int(data["epoch_generation"]),
            is_empty=bool(data["is_empty"]),
            stats={k: FeatureAnchorStat.from_dict(v) for k, v in raw_stats.items()},
        )


@dataclass(frozen=True)
class NormalizedTimberFeature:
    """Normalized feature vector aligned to a canonical timber record."""

    canonical_key: tuple[str, str, int]
    yard_shard: str
    shard_id: int
    epoch_generation: int
    hue_fit: Decimal
    grain_fit: Decimal
    moisture_fit: Decimal
    density_fit: Decimal
    match_relevance: Decimal
    sample_weight: Decimal

    def as_feature_tuple(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        return (self.hue_fit, self.grain_fit, self.moisture_fit, self.density_fit)


class NormProfileVersionError(RuntimeError):
    """Raised when applying or updating a normalization profile with stale generation."""
