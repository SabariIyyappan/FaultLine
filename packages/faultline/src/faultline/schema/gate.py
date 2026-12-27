"""The rule and the report of `faultline gate` (ADR 0016)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from faultline.schema._base import SCHEMA_VERSION, Contract
from faultline.schema.identity import EnvIdentity, PolicyIdentity
from faultline.schema.lifecycle import LifecycleState


class GateVerdict(str, Enum):
    PASSED = "passed"
    BLOCKED = "blocked"
    CANNOT_TELL = "cannot_tell"


class GateRule(Contract):
    alpha: float = Field(
        default=0.05, gt=0.0, lt=1.0, description="Chance of a false block, over the whole gate."
    )
    looks: tuple[int, ...] = Field(
        default=(5, 10, 20, 40), min_length=1, description="Reruns of a case at which to decide."
    )
    clean_episodes: int = Field(default=40, ge=1, description="Pairs of clean episodes.")
    clean_limit: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description="Largest loss on clean episodes that the team accepts. None: only report it.",
    )

    @model_validator(mode="after")
    def _increasing(self) -> GateRule:
        if self.looks[0] < 1 or any(
            b <= a for a, b in zip(self.looks, self.looks[1:], strict=False)
        ):
            raise ValueError("looks must be positive and increasing")
        return self


class GateCase(Contract):
    """One fixed failure, tried again with the candidate."""

    name: str
    capsule_id: str
    verification: str | None = Field(description="Report that showed the failure was fixed.")
    broken_rate: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Failure rate before the repair."
    )
    fixed_rate: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Failure rate after the repair."
    )
    bar: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Rate that separates back from still fixed."
    )
    failures: int = Field(default=0, ge=0)
    attempts: int = Field(default=0, ge=0)
    verdict: GateVerdict
    reason: str
    notes: tuple[str, ...] = Field(default=(), description="Versions that changed since the fix.")


class CleanComparison(Contract):
    """The reference and the candidate on the same clean episodes."""

    pairs: int = Field(ge=0)
    reference_failures: int = Field(default=0, ge=0)
    candidate_failures: int = Field(default=0, ge=0)
    change: float | None = Field(
        default=None, description="Change of the failure rate; negative is better."
    )
    change_low: float | None = None
    change_high: float | None = None
    p_worse: float | None = Field(default=None, description="Exact McNemar, one-sided.")
    verdict: GateVerdict | None = Field(description="None: reported, and does not decide.")
    reason: str


class OtherCase(Contract):
    """A regression case that this gate did not run."""

    name: str
    capsule_id: str
    state: LifecycleState
    reason: str


class GateReport(Contract):
    """Whether a checkpoint brings back a fixed failure or loses clean performance."""

    schema_version: str = SCHEMA_VERSION
    created_at: str
    stack: str
    candidate: PolicyIdentity
    reference: PolicyIdentity
    env_identity: EnvIdentity
    rule: GateRule
    cases: tuple[GateCase, ...]
    clean: CleanComparison
    not_run: tuple[OtherCase, ...] = Field(
        default=(), description="Known failures without a fix, and cases of other setups."
    )
    verdict: GateVerdict
    summary: str
