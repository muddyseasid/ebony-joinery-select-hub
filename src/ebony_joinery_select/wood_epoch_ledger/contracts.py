"""Contracts for SQLite WAL epoch ledger and atomic JSON mirror."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ebony_joinery_select.inlay_rank_accum.contracts import VelocityVector
from ebony_joinery_select.mortise_shard_sum.contracts import JoineryWeightVector
from ebony_joinery_select.warp_mismatch_gate.contracts import WarpGateStateSnapshot


@dataclass(frozen=True)
class GenerationRecord:
    """Persisted epoch generation snapshot across weights, norm profile, and warp gate."""

    generation_id: int
    parent_generation: int | None
    weights: JoineryWeightVector
    velocity: VelocityVector
    step_count: int
    norm_profiles: dict[str, dict[str, Any]]
    gate_state: WarpGateStateSnapshot
    status: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id, "parent_generation": self.parent_generation,
            "weights": self.weights.to_dict(), "velocity": self.velocity.to_dict(),
            "step_count": self.step_count, "norm_profiles": self.norm_profiles,
            "gate_state": self.gate_state.to_dict(), "status": self.status, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class TimberCommitRecord:
    """Committed batch ranking result with idempotent batch key and payload hash."""

    commit_id: int
    batch_key: str
    payload_hash: str
    generation_id: int
    top_k: list[dict[str, Any]]
    aggregate_digest: str
    status: str
    created_at: float
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id, "batch_key": self.batch_key, "payload_hash": self.payload_hash,
            "generation_id": self.generation_id, "top_k": self.top_k, "aggregate_digest": self.aggregate_digest,
            "status": self.status, "created_at": self.created_at, "idempotent_replay": self.idempotent_replay,
        }


@dataclass(frozen=True)
class RetractedTimberRecord:
    """Persisted late-retracted timber block key."""

    carving_zone: str
    timber_sku: str
    lot_seq: int
    reason: str
    retracted_at_gen: int
    created_at: float

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.carving_zone, self.timber_sku, self.lot_seq)


@dataclass(frozen=True)
class RollbackReceipt:
    """Audit receipt returned after atomic version rollback."""

    target_generation: int
    previous_generation: int
    fenced_generations: tuple[int, ...] = field(default_factory=tuple)
    fenced_commit_count: int = 0
    restored_record: GenerationRecord | None = None


class OptimisticLockError(RuntimeError):
    """Raised when expected_generation does not match latest active generation."""


class BatchKeyConflictError(ValueError):
    """Raised when reusing an existing batch_key with a different payload hash."""


class RollbackTargetError(ValueError):
    """Raised when attempting to roll back to a missing or invalid generation."""
