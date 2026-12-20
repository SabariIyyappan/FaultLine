"""The failure capsule manifest (plan section 5)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, JsonValue

from faultline.schema._base import SCHEMA_VERSION, Contract
from faultline.schema.capabilities import Capabilities
from faultline.schema.divergence import ChannelSpec
from faultline.schema.identity import EnvIdentity, PolicyIdentity
from faultline.schema.perturbation import PerturbationPoint, PerturbationSpace
from faultline.schema.recipe import ConstructionRecipe


class ArtifactRole(str, Enum):
    STEPS = "steps"
    INFERENCE = "inference"
    STATE = "state"
    MEDIA = "media"
    OTHER = "other"


class ArtifactRef(Contract):
    path: str = Field(description="POSIX path relative to the capsule directory.")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)
    role: ArtifactRole
    media_type: str | None = None


class Outcome(Contract):
    success: bool
    oracle: str | None = Field(default=None, description="Oracle that flagged the rollout.")
    failure_mode: str | None = None
    termination_reason: str | None = None
    episode_length: int = Field(ge=0)


class SourceRef(Contract):
    """Where the captured rollout came from."""

    eval_id: str
    episode_id: str
    failure_source: str = Field(description="For example 'evaluation', 'discovery', 'provael'.")
    runner: str | None = None
    stack: str | None = Field(default=None, description="Installed stack name that produced it.")


class EpisodeInfo(Contract):
    """How the captured episode was run, so it can be re-created.

    A test loop FaultLine does not own may not know every value; ``None`` means "not recorded".
    """

    seed: int | None = Field(default=None, description="Environment seed, if recorded.")
    max_steps: int | None = Field(default=None, ge=1, description="Step budget, if recorded.")
    initial_state_id: str | None = None
    start_step: int = Field(
        default=0, ge=0, description="First captured step; non-zero when a ring buffer trimmed it."
    )


class CapsuleManifest(Contract):
    """Immutable description of one failure capsule. Its hash is the capsule ID."""

    schema_version: str = SCHEMA_VERSION
    faultline_version: str
    captured_at: str = Field(description="UTC ISO-8601 timestamp of capture.")
    source: SourceRef
    policy: PolicyIdentity
    env: EnvIdentity
    recipe: ConstructionRecipe
    capabilities: Capabilities
    channels: tuple[ChannelSpec, ...] = ()
    perturbation_space: PerturbationSpace | None = None
    perturbation_point: PerturbationPoint | None = None
    episode: EpisodeInfo
    outcome: Outcome
    initial_snapshot: str | None = Field(
        default=None, description="Array-group name of the initial dynamic-state snapshot."
    )
    parent_id: str | None = Field(default=None, description="Source capsule if minimized.")
    artifacts: tuple[ArtifactRef, ...] = ()
    extra: dict[str, JsonValue] = Field(default_factory=dict)
