"""Contracts for seasonal moisture-warp drift gating and yard-lot softmax weighting."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class WarpGateConfig:
    """Thresholds governing moisture-warp drift detection and yard quarantine."""

    target_moisture_pct: Decimal = Decimal("11.5")
    quarantine_moisture_delta: Decimal = Decimal("4.5")
    quarantine_spread_limit: Decimal = Decimal("3.5")
    drift_alert_threshold: Decimal = Decimal("2.2")
    ema_alpha: Decimal = Decimal("0.30")
    logit_temperature: Decimal = Decimal("1.0")


@dataclass(frozen=True)
class YardTelemetrySummary:
    """Aggregated moisture and warp stability metrics for one timber yard shard."""

    yard_shard: str
    sample_count: int
    median_moisture: Decimal
    moisture_spread: Decimal
    mean_abs_deviation: Decimal
    stability_logit: Decimal
    quarantined: bool
    quarantine_reason: str = ""


@dataclass(frozen=True)
class GateAuditDecision:
    """Version-fenced gate decision with yard softmax weights and quarantine flags."""

    generation: int
    yard_weights: dict[str, Decimal]
    quarantined_yards: frozenset[str]
    yard_summaries: tuple[YardTelemetrySummary, ...]
    batch_drift_score: Decimal
    ema_drift_score: Decimal
    drift_alert: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "yard_weights": {k: str(v) for k, v in sorted(self.yard_weights.items())},
            "quarantined_yards": sorted(self.quarantined_yards),
            "batch_drift_score": str(self.batch_drift_score),
            "ema_drift_score": str(self.ema_drift_score),
            "drift_alert": self.drift_alert,
        }


@dataclass(frozen=True)
class WarpGateStateSnapshot:
    """Serializable gate state stored in epoch ledger for atomic rollback."""

    active_generation: int
    ema_drift_score: Decimal
    evaluations_count: int
    quarantine_history: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_generation": self.active_generation,
            "ema_drift_score": str(self.ema_drift_score),
            "evaluations_count": self.evaluations_count,
            "quarantine_history": dict(sorted(self.quarantine_history.items())),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WarpGateStateSnapshot:
        raw_hist = data.get("quarantine_history", {})
        return cls(
            active_generation=int(data["active_generation"]),
            ema_drift_score=Decimal(str(data["ema_drift_score"])),
            evaluations_count=int(data["evaluations_count"]),
            quarantine_history={str(k): int(v) for k, v in raw_hist.items()},
        )


class GateVersionMismatchError(RuntimeError):
    """Raised when yard drift evaluation or update carries a stale generation."""
