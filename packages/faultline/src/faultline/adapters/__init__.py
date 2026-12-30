"""Adapter contracts and runtime types (plan section 12)."""

from faultline.adapters.protocols import (
    ArtifactStore,
    Demonstrations,
    EnvAdapter,
    FailureOracle,
    FailureSource,
    NativeRandomness,
    PolicyAdapter,
    RepairBackend,
    RolloutObserver,
    Tracker,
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
    "ArtifactStore",
    "DemoCopy",
    "Demonstrations",
    "EnvAdapter",
    "EpisodeContext",
    "EpisodeSpec",
    "FailureOracle",
    "FailureSource",
    "InferenceOutput",
    "NativeRandomness",
    "Observation",
    "OracleVerdict",
    "PolicyAdapter",
    "RepairBackend",
    "RolloutObserver",
    "Snapshot",
    "StepOutput",
    "Tracker",
]
