"""Policy and environment identity (plan section 5.1 and 5.2)."""

from __future__ import annotations

from pydantic import Field, JsonValue

from faultline.schema._base import Contract


class ActionChunkConfig(Contract):
    """How the policy groups actions into chunks."""

    chunk_size: int = Field(ge=1, description="Number of actions predicted per inference.")
    n_action_steps: int = Field(ge=1, description="Number of predicted actions executed per chunk.")


class PolicyIdentity(Contract):
    """Everything needed to know which policy produced a rollout."""

    name: str = Field(description="Policy family or adapter name, e.g. 'smolvla'.")
    checkpoint: str = Field(description="Checkpoint identifier, e.g. a Hub repo id or a path.")
    content_hash: str | None = Field(
        default=None, description="Immutable content hash of the weights, when available."
    )
    revision: str | None = Field(default=None, description="Immutable checkpoint revision.")
    config: dict[str, JsonValue] = Field(default_factory=dict)
    processor_revision: str | None = Field(
        default=None, description="Revision or hash of preprocessing/normalization."
    )
    action_chunk: ActionChunkConfig | None = None
    versions: dict[str, str] = Field(
        default_factory=dict, description="Framework and library versions, e.g. lerobot, torch."
    )
    runtime: dict[str, str] = Field(
        default_factory=dict, description="Device, CUDA, and runtime details."
    )


class EnvIdentity(Contract):
    """Everything needed to know which environment and task a rollout ran in."""

    benchmark: str
    suite: str | None = None
    task: str
    task_version: str | None = None
    versions: dict[str, str] = Field(
        default_factory=dict, description="Simulator and benchmark versions, e.g. mujoco, libero."
    )
    image_digest: str | None = Field(default=None, description="Container image digest, if any.")
    reset_mode: str | None = Field(default=None, description="For example 'hard' or 'soft'.")
    initial_state_id: str | None = None
    env_seed: int | None = None
