"""Contracts for six-mode parity verification, fault-replay, and bounded benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class ModeExecutionSummary:
    """Deterministic summary for one execution mode (single/micro/full/shuffled/sharded/padded)."""

    mode: str
    top_k_skus: tuple[str, ...]
    total_weighted_score: Decimal
    mean_weighted_score: Decimal
    aggregate_digest: str
    updated_weights: tuple[Decimal, Decimal, Decimal, Decimal]
    active_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "top_k_skus": list(self.top_k_skus),
            "total_weighted_score": str(self.total_weighted_score),
            "mean_weighted_score": str(self.mean_weighted_score),
            "aggregate_digest": self.aggregate_digest,
            "updated_weights": [str(w) for w in self.updated_weights],
            "active_count": self.active_count,
        }


@dataclass(frozen=True)
class SixModeParityReport:
    """Comparison across all six execution modes verifying zero numerical drift."""

    all_passed: bool
    reference_mode: str
    max_score_diff: Decimal
    max_weight_diff: Decimal
    mismatched_modes: tuple[str, ...] = field(default_factory=tuple)
    mode_summaries: tuple[ModeExecutionSummary, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "reference_mode": self.reference_mode,
            "max_score_diff": str(self.max_score_diff),
            "max_weight_diff": str(self.max_weight_diff),
            "mismatched_modes": list(self.mismatched_modes),
            "modes": [m.to_dict() for m in self.mode_summaries],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification report covering six-mode parity, idempotency, retraction, and rollback."""

    passed: bool
    six_mode_parity: bool
    idempotent_replay_ok: bool
    batch_conflict_rejected: bool
    retraction_parity_ok: bool
    rollback_fenced_modules: tuple[str, ...]
    stale_generation_blocked: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "six_mode_parity": self.six_mode_parity,
            "idempotent_replay_ok": self.idempotent_replay_ok,
            "batch_conflict_rejected": self.batch_conflict_rejected,
            "retraction_parity_ok": self.retraction_parity_ok,
            "rollback_fenced_modules": list(self.rollback_fenced_modules),
            "stale_generation_blocked": self.stale_generation_blocked,
            "details": self.details,
        }


@dataclass(frozen=True)
class BoundedBenchReport:
    """Throughput, P95 latency, and tracemalloc peak memory metrics."""

    items: int
    batch_size: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    memory_bounded_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "memory_bounded_ok": self.memory_bounded_ok,
        }
