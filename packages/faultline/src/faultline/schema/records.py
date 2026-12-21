"""Per-step records produced by the two capture points (plan section 4.1)."""

from __future__ import annotations

from pydantic import Field

from faultline.schema._base import Contract


class JoinKey(Contract):
    """Key joining environment-side and policy-side records."""

    eval_id: str
    episode_id: str
    step: int = Field(ge=0)
    chunk_index: int = Field(ge=0)
    seq: int = Field(ge=0, description="Runner message sequence number.")


class StepRecord(Contract):
    """Environment-side record for one environment step."""

    key: JoinKey
    timestamp: float | None = None
    executed_action: tuple[float, ...]
    channels: dict[str, tuple[float, ...]] = Field(
        default_factory=dict, description="Flattened values of env-side comparison channels."
    )
    perturbation_draws: tuple[float, ...] = Field(
        default=(), description="Random draws used by per-step perturbations at this step."
    )
    reward: float | None = None
    done: bool = False


class InferenceRecord(Contract):
    """Policy-side record for one inference call (one action chunk)."""

    key: JoinKey
    timestamp: float | None = None
    stochastic_input_ref: str | None = Field(
        default=None, description="Array name in the capsule state store holding the input."
    )
    predicted_chunk: tuple[tuple[float, ...], ...]
    arrival_delay_steps: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Async inference only: steps between requesting this chunk and its first action. "
            "The key's step is when the chunk arrived. None means synchronous inference."
        ),
    )
    channels: dict[str, tuple[float, ...]] = Field(
        default_factory=dict, description="Flattened values of policy-side comparison channels."
    )
