"""Shared contracts of FaultLine.

Every model here is part of the public, versioned capsule schema (see ADR 0002).
"""

from faultline.schema._base import SCHEMA_VERSION, Contract
from faultline.schema.capabilities import Capabilities, EnvCapabilities, PolicyCapabilities
from faultline.schema.conformance import CheckResult, CheckStatus, ConformanceReport
from faultline.schema.divergence import (
    Calibration,
    ChannelCalibration,
    ChannelLayer,
    ChannelSpec,
    ConfirmationMethod,
    DivergenceCandidate,
    DivergenceReport,
    ReproductionVerdict,
    ResetCheck,
    ResetComparison,
    ResetDifference,
    ResetStatus,
)
from faultline.schema.gate import (
    CleanComparison,
    GateCase,
    GateReport,
    GateRule,
    GateVerdict,
    OtherCase,
)
from faultline.schema.identity import ActionChunkConfig, EnvIdentity, PolicyIdentity
from faultline.schema.lifecycle import (
    ALLOWED_TRANSITIONS,
    InvalidTransitionError,
    LifecycleState,
    can_transition,
)
from faultline.schema.manifest import (
    ArtifactRef,
    ArtifactRole,
    CapsuleManifest,
    EpisodeInfo,
    Outcome,
    SourceRef,
)
from faultline.schema.minimization import (
    MinimizationReport,
    MinimizationStatus,
    MinimizationStep,
)
from faultline.schema.perturbation import (
    AxisKind,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
    PerturbationValue,
)
from faultline.schema.recipe import ConstructionRecipe
from faultline.schema.records import InferenceRecord, JoinKey, StepRecord
from faultline.schema.repair import (
    AxisRange,
    GroupKind,
    GroupResult,
    HeldOut,
    RepairLineage,
    RepairPlan,
    RepairTarget,
    VerificationReport,
    VerificationRule,
    VerificationVerdict,
)
from faultline.schema.reproduction import (
    AttemptKind,
    ReproductionLevel,
    ReproductionResult,
    VerificationMode,
)
from faultline.schema.validation import (
    Baseline,
    ValidationReport,
    ValidationRule,
    ValidationVerdict,
)

__all__ = [
    "ALLOWED_TRANSITIONS",
    "SCHEMA_VERSION",
    "ActionChunkConfig",
    "ArtifactRef",
    "ArtifactRole",
    "AttemptKind",
    "AxisKind",
    "AxisRange",
    "Baseline",
    "Calibration",
    "Capabilities",
    "CapsuleManifest",
    "ChannelCalibration",
    "ChannelLayer",
    "ChannelSpec",
    "CheckResult",
    "CheckStatus",
    "CleanComparison",
    "ConfirmationMethod",
    "ConformanceReport",
    "ConstructionRecipe",
    "Contract",
    "DivergenceCandidate",
    "DivergenceReport",
    "EnvCapabilities",
    "EnvIdentity",
    "EpisodeInfo",
    "GateCase",
    "GateReport",
    "GateRule",
    "GateVerdict",
    "GroupKind",
    "GroupResult",
    "HeldOut",
    "InferenceRecord",
    "InvalidTransitionError",
    "JoinKey",
    "LifecycleState",
    "MinimizationReport",
    "MinimizationStatus",
    "MinimizationStep",
    "OtherCase",
    "Outcome",
    "PerturbationAxis",
    "PerturbationPoint",
    "PerturbationSpace",
    "PerturbationValue",
    "PolicyCapabilities",
    "PolicyIdentity",
    "RepairLineage",
    "RepairPlan",
    "RepairTarget",
    "ReproductionLevel",
    "ReproductionResult",
    "ReproductionVerdict",
    "ResetCheck",
    "ResetComparison",
    "ResetDifference",
    "ResetStatus",
    "SourceRef",
    "StepRecord",
    "ValidationReport",
    "ValidationRule",
    "ValidationVerdict",
    "VerificationMode",
    "VerificationReport",
    "VerificationRule",
    "VerificationVerdict",
    "can_transition",
]
