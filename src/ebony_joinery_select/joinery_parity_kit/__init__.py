"""Public API for six-mode parity verification, fault-replay, and benchmarking."""

from .contracts import (
    BoundedBenchReport,
    FaultReplayReport,
    ModeExecutionSummary,
    SixModeParityReport,
)
from .service import (
    EXECUTION_MODES,
    JoineryParityVerifier,
    build_sample_timber_catalog,
)

__all__ = [
    "BoundedBenchReport",
    "EXECUTION_MODES",
    "FaultReplayReport",
    "JoineryParityVerifier",
    "ModeExecutionSummary",
    "SixModeParityReport",
    "build_sample_timber_catalog",
]
