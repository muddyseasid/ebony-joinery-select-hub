"""Public API for bog-wood patch-timber candidate slicing."""

from .contracts import (
    CanonicalTimberRecord,
    IntakeSliceReport,
    RepairQuerySpec,
    TimberCandidateInput,
    TimberIntakeError,
)
from .service import (
    TimberCandidateSlicer,
    compute_canonical_shard,
    compute_intake_digest,
)

__all__ = [
    "CanonicalTimberRecord",
    "IntakeSliceReport",
    "RepairQuerySpec",
    "TimberCandidateInput",
    "TimberCandidateSlicer",
    "TimberIntakeError",
    "compute_canonical_shard",
    "compute_intake_digest",
]
