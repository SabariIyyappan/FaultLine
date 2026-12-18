"""Reproduction levels and results (plan section 6)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from faultline.schema._base import SCHEMA_VERSION, Contract


class ReproductionLevel(str, Enum):
    """How faithfully a capsule was reproduced. Ordered from strongest to weakest."""

    EXACT_EXECUTION_REPLAY = "exact_execution_replay"
    TRAJECTORY_REPLAY = "trajectory_replay"
    STATISTICAL_REPRODUCTION = "statistical_reproduction"
    NOT_REPRODUCED = "not_reproduced"

    @property
    def rank(self) -> int:
        """Lower is stronger."""
        return _LEVEL_ORDER.index(self)

    def weaker_of(self, other: ReproductionLevel) -> ReproductionLevel:
        return self if self.rank >= other.rank else other


_LEVEL_ORDER = [
    ReproductionLevel.EXACT_EXECUTION_REPLAY,
    ReproductionLevel.TRAJECTORY_REPLAY,
    ReproductionLevel.STATISTICAL_REPRODUCTION,
    ReproductionLevel.NOT_REPRODUCED,
]


class AttemptKind(str, Enum):
    ACTION_REPLAY = "action_replay"
    POLICY_RERUN = "policy_rerun"
    CROSS_VERSION_REPLAY = "cross_version_replay"
    SEED_ONLY = "seed_only"


class VerificationMode(str, Enum):
    DEFAULT = "default"
    DETERMINISTIC = "deterministic"
    CPU = "cpu"


class ReproductionResult(Contract):
    """Outcome of one reproduction attempt (or a batch of reruns) for one capsule."""

    schema_version: str = SCHEMA_VERSION
    capsule_id: str
    kind: AttemptKind
    level: ReproductionLevel
    attempts: int = Field(ge=1)
    outcome_reproductions: int = Field(ge=0, description="Attempts with the same outcome.")
    failure_mode_reproductions: int = Field(
        ge=0, description="Attempts with the same outcome and the same failure mode."
    )
    tolerances: dict[str, float] = Field(default_factory=dict)
    calibration_ref: str | None = None
    verification_mode: VerificationMode = VerificationMode.DEFAULT
    used_captured_stochastic_input: bool | None = None
    divergence_ref: str | None = None
    notes: str | None = None
