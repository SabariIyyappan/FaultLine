"""Adapter contracts and runtime types."""

from faultline.adapters.protocols import (
    Demonstrations,
    EnvAdapter,
    FailureOracle,
    PolicyAdapter,
    RepairBackend,
    RolloutObserver,
)
from faultline.adapters.types import (
    Array,
    DemoCopy,
    EpisodeContext,
    EpisodeSpec,
    InferenceOutput,
    Observation,
    OracleVerdict,
    Snapshot,
    StepOutput,
)

__all__ = [
    "Array",
    "DemoCopy",
    "Demonstrations",
    "EnvAdapter",
    "EpisodeContext",
    "EpisodeSpec",
    "FailureOracle",
    "InferenceOutput",
    "Observation",
    "OracleVerdict",
    "PolicyAdapter",
    "RepairBackend",
    "RolloutObserver",
    "Snapshot",
    "StepOutput",
]
