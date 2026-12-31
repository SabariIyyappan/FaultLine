"""Comparison channels and divergence reports (plan section 4.4 and 12.5)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from faultline.schema._base import SCHEMA_VERSION, Contract


class ChannelLayer(str, Enum):
    """Causal layer of a channel (plan section 4.4), used to localise and confirm divergence."""

    SCENE_STATE = "scene_state"
    ROBOT_OBJECT_STATE = "robot_object_state"
    OBSERVATION = "observation"
    MODEL_INPUT = "model_input"
    STOCHASTIC_INPUT = "stochastic_input"
    PREDICTED_ACTION = "predicted_action"
    EXECUTED_ACTION = "executed_action"


class ChannelSpec(Contract):
    """One adapter-declared comparison channel, in causal order."""

    name: str = Field(description="Name used in the recorded channels.")
    layer: ChannelLayer | None = Field(
        default=None, description="Causal layer; channels without one cannot be substituted."
    )
    order: int = Field(ge=0, description="Causal position; lower is earlier in the step.")
    side: str = Field(description="'env' or 'policy': which capture point produces it.")
    units: str | None = Field(default=None, description="Unit of the values, for display.")
    default_tolerance: float = Field(
        ge=0.0, description="Largest difference that still counts as equal without a calibration."
    )
    trajectory_tolerance: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "If set, the channel defines the trajectory for the trajectory-replay level and must "
            "stay within this looser tolerance."
        ),
    )
    description: str | None = None


class DivergenceCandidate(Contract):
    step: int = Field(ge=0, description="Index into the capsule's recorded steps.")
    channel: str
    layer: ChannelLayer | None = None
    error: float = Field(ge=0.0, description="Max absolute difference at this step.")
    tolerance: float = Field(ge=0.0)


class ConfirmationMethod(str, Enum):
    SUBSTITUTION = "substitution"
    OBSERVED = "observed"


class ReproductionVerdict(str, Enum):
    """What a rerun says about a captured failure (ADR 0011)."""

    REPRODUCED = "reproduced"
    EXPLAINED = "explained"
    """Another outcome, with a cause confirmed by substitution."""
    UNEXPLAINED = "unexplained"


class ResetStatus(str, Enum):
    CONSISTENT = "consistent"
    DIFFERENT = "different"
    NOT_CHECKED = "not_checked"


class ResetDifference(Contract):
    name: str = Field(description="Snapshot entry, or 'observation.<key>'.")
    error: float | None = Field(
        ge=0.0, description="Max absolute difference; null if the values cannot be subtracted."
    )
    tolerance: float = Field(ge=0.0)


class ResetComparison(Contract):
    status: ResetStatus
    reason: str | None = Field(default=None, description="Why it was not checked.")
    differences: tuple[ResetDifference, ...] = ()


class ResetCheck(Contract):
    """Whether the environment's own reset can be trusted, which restoring a snapshot hides."""

    after_use: ResetComparison = Field(
        description="A reset on a new scene against a reset after some steps."
    )
    saved_start: ResetComparison = Field(
        description="A reset on a new scene against the capsule's saved starting state."
    )
    setup_changes: tuple[str, ...] = Field(
        default=(), description="Environment identity fields that changed since capture."
    )
    summary: str

    @property
    def problem(self) -> bool:
        """Whether the reset itself looks faulty.

        Another start after the setup changed is expected drift, not evidence of a fault.
        """
        return self.after_use.status is ResetStatus.DIFFERENT or (
            self.saved_start.status is ResetStatus.DIFFERENT and not self.setup_changes
        )


class DivergenceReport(Contract):
    schema_version: str = SCHEMA_VERSION
    capsule_id: str
    attempt_kind: str
    calibration_ref: str | None = None
    verification_mode: str = "default"
    diverged: bool
    outcome_reproduced: bool
    first: DivergenceCandidate | None = None
    confirmed: DivergenceCandidate | None = None
    confirmation_method: ConfirmationMethod = ConfirmationMethod.OBSERVED
    candidates: tuple[DivergenceCandidate, ...] = ()
    verdict: ReproductionVerdict | None = None
    reset: ResetCheck | None = Field(default=None, description="Null if the check was not run.")
    summary: str


class ChannelCalibration(Contract):
    noise_floor: float = Field(ge=0.0, description="Largest error seen between faithful replays.")
    tolerance: float = Field(ge=0.0)


class Calibration(Contract):
    """Measured per-channel tolerances for one stack on one platform (plan section 4.4)."""

    schema_version: str = SCHEMA_VERSION
    created_at: str
    stack: str | None
    env_versions: dict[str, str]
    policy_versions: dict[str, str]
    platform: dict[str, str]
    verification_mode: str
    episodes: int = Field(ge=1)
    margin: float = Field(ge=1.0)
    min_tolerance: float = Field(ge=0.0)
    channels: dict[str, ChannelCalibration]

    def tolerances(self) -> dict[str, float]:
        return {name: c.tolerance for name, c in self.channels.items()}
