"""Baselines and validation reports (plan section 4.5, ADR 0012)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from faultline.schema._base import SCHEMA_VERSION, Contract
from faultline.schema.identity import EnvIdentity, PolicyIdentity


class Baseline(Contract):
    """How often a policy fails clean episodes of a task, and in which ways."""

    schema_version: str = SCHEMA_VERSION
    created_at: str
    stack: str | None
    env_identity: EnvIdentity
    policy_identity: PolicyIdentity
    episodes: int = Field(ge=1)
    failure_modes: dict[str, int] = Field(
        description="Failed episodes by failure mode. One episode can show several."
    )
    failed: int | None = Field(
        default=None,
        ge=0,
        description="Failed episodes, each counted once. None: modes do not overlap.",
    )
    oracles: tuple[str, ...] = Field(
        default=("task_outcome",), description="Oracles that looked at every episode."
    )
    base_seed: int
    max_steps: int = Field(ge=1)

    @property
    def failures(self) -> int:
        return sum(self.failure_modes.values()) if self.failed is None else self.failed


class ValidationRule(Contract):
    """Declared before the reruns and stored with the result."""

    alpha: float = Field(default=0.05, gt=0.0, lt=1.0, description="Error rate over all looks.")
    margin: float = Field(default=0.10, ge=0.0, lt=1.0, description="Added to the baseline rate.")
    looks: tuple[int, ...] = Field(
        default=(5, 10, 20, 40), min_length=1, description="Attempts at which to decide."
    )

    @model_validator(mode="after")
    def _increasing(self) -> ValidationRule:
        if self.looks[0] < 1 or any(
            b <= a for a, b in zip(self.looks, self.looks[1:], strict=False)
        ):
            raise ValueError("looks must be positive and increasing")
        return self


class ValidationVerdict(str, Enum):
    VALIDATED = "validated"
    REJECTED = "rejected"
    FLAKY = "flaky"


class ValidationReport(Contract):
    schema_version: str = SCHEMA_VERSION
    created_at: str
    stack: str | None
    capsule_id: str
    failure_mode: str
    rule: ValidationRule
    baseline_ref: str
    baseline_rate: float = Field(ge=0.0, le=1.0, description="Clean rate of this failure mode.")
    threshold: float = Field(ge=0.0, le=1.0)
    deterministic: bool = Field(description="One rerun decided, because every rerun is the same.")
    hits: int = Field(ge=0)
    attempts: int = Field(ge=1)
    p_value: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Corrected for the looks; null if deterministic."
    )
    candidates: int = Field(default=1, ge=1, description="Capsules validated together.")
    verdict: ValidationVerdict
    summary: str
