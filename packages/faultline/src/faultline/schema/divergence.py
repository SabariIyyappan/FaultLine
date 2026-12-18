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

    name: str
    layer: ChannelLayer | None = Field(
        default=None, description="Causal layer; channels without one cannot be substituted."
    )
    order: int = Field(ge=0, description="Causal position; lower is earlier in the step.")
    side: str = Field(description="'env' or 'policy': which capture point produces it.")
    units: str | None = None
    default_tolerance: float = Field(ge=0.0)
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
