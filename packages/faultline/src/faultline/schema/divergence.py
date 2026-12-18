"""Comparison channels and divergence reports (plan section 4.4 and 12.5)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from faultline.schema._base import SCHEMA_VERSION, Contract


class ChannelSpec(Contract):
    """One adapter-declared comparison channel, in causal order."""

    name: str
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
    step: int = Field(ge=0)
    channel: str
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
    diverged: bool
    first: DivergenceCandidate | None = None
    confirmed: DivergenceCandidate | None = None
    confirmation_method: ConfirmationMethod = ConfirmationMethod.OBSERVED
    candidates: tuple[DivergenceCandidate, ...] = ()
    summary: str
