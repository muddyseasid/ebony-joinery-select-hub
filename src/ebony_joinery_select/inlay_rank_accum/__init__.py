"""Public API for momentum-damped micro-batch joinery ranking gradient accumulation."""

from .contracts import (
    AccumulatorConfig,
    AccumulatorSnapshot,
    GradientStepReport,
    StaleGenerationError,
    VelocityVector,
)
from .service import InlayRankAccumulator

__all__ = [
    "AccumulatorConfig",
    "AccumulatorSnapshot",
    "GradientStepReport",
    "InlayRankAccumulator",
    "StaleGenerationError",
    "VelocityVector",
]
