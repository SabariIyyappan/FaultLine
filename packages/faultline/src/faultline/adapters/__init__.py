"""Adapter contracts and runtime types (plan section 12)."""

from faultline.adapters.protocols import (
    ArtifactStore,
    EnvAdapter,
    FailureOracle,
    FailureSource,
    PolicyAdapter,
    RepairBackend,
    RolloutObserver,
    RunnerAdapter,
    Tracker,
)
from faultline.adapters.types import (
    Array,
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
    "EnvAdapter",
    "EpisodeContext",
    "EpisodeSpec",
    "FailureOracle",
    "FailureSource",
    "InferenceOutput",
    "Observation",
    "OracleVerdict",
    "PolicyAdapter",
    "RepairBackend",
    "RolloutObserver",
    "RunnerAdapter",
    "Snapshot",
    "StepOutput",
    "Tracker",
]
