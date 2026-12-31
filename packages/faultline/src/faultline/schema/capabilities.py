"""Capabilities declared by adapters and recorded in capsules (plan section 12.4)."""

from __future__ import annotations

from pydantic import Field

from faultline.schema._base import Contract


class PolicyCapabilities(Contract):
    stochastic_input_control: bool = Field(
        description="Policy accepts an explicitly supplied stochastic input (e.g. action noise)."
    )
    deterministic_inference: bool = Field(
        description="Same observation and stochastic input always give the same action chunk."
    )
    exposes_model_input: bool = Field(
        default=False, description="Processed model input is available for divergence analysis."
    )


class EnvCapabilities(Contract):
    snapshot_restore: bool = Field(description="Full dynamic state can be saved and restored.")
    restageable_initial_condition: bool = Field(
        description="The initial condition can be re-created (sim reset by id, physical re-staging)."
    )
    deterministic_physics: bool = Field(
        description="Same state and action always give the same next state."
    )
    build_time_perturbations: bool = Field(
        default=False, description="Perturbations are applied when the scene is built."
    )
    step_perturbations: bool = Field(
        default=False, description="Perturbations draw random numbers during steps."
    )


class Capabilities(Contract):
    """Capabilities in effect for a capsule, as declared or as measured by the conformance kit."""

    policy: PolicyCapabilities
    env: EnvCapabilities
    measured: bool = Field(
        default=False, description="True if verified by the conformance kit rather than declared."
    )
