"""Contracts for bog-wood patch-timber candidate intake and canonical slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class TimberCandidateInput:
    """Raw yard scan record for a candidate ancient bog-wood patch timber."""

    carving_zone: str
    timber_sku: str
    lot_seq: int
    yard_shard: str
    recorded_ts: float
    delta_e_lab: Any
    grain_pitch_mm: Any
    moisture_pct: Any
    janka_density: Any
    match_relevance: Any = "0.5"
    sample_weight: Any = "1.0"
    is_padded: bool = False
    is_cracked: bool = False


@dataclass(frozen=True)
class RepairQuerySpec:
    """Carving-zone restoration query specifying causal yard inventory cutoff."""

    query_id: str
    carving_zone: str
    cutoff_ts: float
    shard_count: int = 4
    target_grain_pitch_mm: Decimal = Decimal("2.4")
    target_moisture_pct: Decimal = Decimal("11.5")
    target_janka_density: Decimal = Decimal("1850")
    batch_key: str = "default-batch"


@dataclass(frozen=True)
class CanonicalTimberRecord:
    """Validated exact-precision candidate timber with deterministic sharding key."""

    carving_zone: str
    timber_sku: str
    lot_seq: int
    yard_shard: str
    shard_id: int
    recorded_ts: Decimal
    delta_e_lab: Decimal
    grain_pitch_mm: Decimal
    moisture_pct: Decimal
    janka_density: Decimal
    match_relevance: Decimal
    sample_weight: Decimal

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.carving_zone, self.timber_sku, self.lot_seq)


@dataclass(frozen=True)
class IntakeSliceReport:
    """Audit result of candidate timber intake, filtering, and sharding."""

    query_id: str
    batch_key: str
    accepted: tuple[CanonicalTimberRecord, ...]
    dropped_future: int = 0
    dropped_masked: int = 0
    dropped_non_finite: int = 0
    dropped_duplicate: int = 0
    dropped_wrong_zone: int = 0
    intake_digest: str = ""
    shard_distribution: dict[int, int] = field(default_factory=dict)


class TimberIntakeError(ValueError):
    """Raised when repair query configuration is invalid."""
