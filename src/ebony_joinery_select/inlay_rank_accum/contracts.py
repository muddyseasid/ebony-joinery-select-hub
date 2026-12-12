"""Contracts for momentum-damped micro-batch joinery ranking gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from ebony_joinery_select.mortise_shard_sum.contracts import JoineryWeightVector


@dataclass(frozen=True)
class AccumulatorConfig:
    """Hyperparameters for momentum-damped joinery ranking updates."""

    base_lr: Decimal = Decimal("0.05")
    momentum: Decimal = Decimal("0.80")
    decay_rate: Decimal = Decimal("0.02")
    max_grad_norm: Decimal = Decimal("1.50")


@dataclass(frozen=True)
class VelocityVector:
    """Four-axis momentum velocity state in exact Decimal."""

    v_hue: Decimal = Decimal("0")
    v_grain: Decimal = Decimal("0")
    v_moisture: Decimal = Decimal("0")
    v_density: Decimal = Decimal("0")

    def as_tuple(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        return (self.v_hue, self.v_grain, self.v_moisture, self.v_density)

    def to_dict(self) -> dict[str, str]:
        return {
            "v_hue": str(self.v_hue),
            "v_grain": str(self.v_grain),
            "v_moisture": str(self.v_moisture),
            "v_density": str(self.v_density),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VelocityVector:
        return cls(
            v_hue=Decimal(str(data["v_hue"])),
            v_grain=Decimal(str(data["v_grain"])),
            v_moisture=Decimal(str(data["v_moisture"])),
            v_density=Decimal(str(data["v_density"])),
        )


@dataclass(frozen=True)
class AccumulatorSnapshot:
    """Serializable checkpoint of weights, velocity, step count, and generation."""

    generation: int
    step_count: int
    weights: JoineryWeightVector
    velocity: VelocityVector
    staged_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "step_count": self.step_count,
            "weights": self.weights.to_dict(),
            "velocity": self.velocity.to_dict(),
            "staged_count": self.staged_count,
        }


@dataclass(frozen=True)
class GradientStepReport:
    """Outcome of applying a momentum-damped ranking-weight optimization step."""

    generation: int
    step_count: int
    effective_lr: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    used_samples: int
    mean_gradient: tuple[Decimal, Decimal, Decimal, Decimal]
    updated_weights: JoineryWeightVector
    updated_velocity: VelocityVector


class StaleGenerationError(RuntimeError):
    """Raised when staging or stepping gradients against a fenced generation."""
