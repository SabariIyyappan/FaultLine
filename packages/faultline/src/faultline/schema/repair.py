"""Repair plans, training-data lineage, and verification reports (ADR 0015)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, JsonValue, model_validator

from faultline.schema._base import SCHEMA_VERSION, Contract
from faultline.schema.identity import EnvIdentity, PolicyIdentity
from faultline.schema.perturbation import PerturbationPoint, PerturbationSpace


class AxisRange(Contract):
    """Values of one numeric axis that repair data may use."""

    axis: str
    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> AxisRange:
        if self.low > self.high:
            raise ValueError(f"range of {self.axis!r} is empty")
        return self


class RepairTarget(Contract):
    """A failure to fix: the scene and perturbation of a promoted capsule."""

    capsule_id: str
    failure_mode: str
    seed: int
    initial_state_id: str | None = None
    point: PerturbationPoint


class HeldOut(Contract):
    """A condition that repair data must not contain."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    point: PerturbationPoint


class VerificationRule(Contract):
    alpha: float = Field(
        default=0.05, gt=0.0, lt=1.0, description="Level at which a difference is called clear."
    )
    clean_margin: float | None = Field(
        default=None, ge=0.0, lt=1.0, description="No longer used (ADR 0017); kept for old plans."
    )


class RepairPlan(Contract):
    """Fixed before training. Its content hash identifies it."""

    schema_version: str = SCHEMA_VERSION
    created_at: str
    stack: str
    base_policy: PolicyIdentity
    env_identity: EnvIdentity
    space: PerturbationSpace
    targets: tuple[RepairTarget, ...] = Field(min_length=1)
    training_ranges: tuple[AxisRange, ...] = Field(
        description="Axes not listed stay nominal in repair data."
    )
    held_out: tuple[HeldOut, ...] = ()
    clean_fraction: float = Field(
        default=0.5, ge=0.0, lt=1.0, description="Share of unchanged examples in the training data."
    )
    episodes: int = Field(default=40, ge=1, description="Pairs per group.")
    base_seed: int = Field(default=2_000_000, description="First scene seed of the other groups.")
    max_steps: int = Field(ge=1)
    rule: VerificationRule = VerificationRule()

    def trains_on(self, point: PerturbationPoint) -> bool:
        """Whether repair data may contain ``point``."""
        ranges = {r.axis: r for r in self.training_ranges}
        for axis in self.space.axes:
            value = point.values.get(axis.name, axis.nominal)
            allowed = ranges.get(axis.name)
            if value == axis.nominal:
                continue
            if allowed is None or isinstance(value, str):
                return False
            if not allowed.low <= value <= allowed.high:
                return False
        return True

    @model_validator(mode="after")
    def _separate(self) -> RepairPlan:
        axes = {a.name for a in self.space.axes}
        names = [r.axis for r in self.training_ranges]
        if unknown := sorted(set(names) - axes):
            raise ValueError(f"unknown perturbation axes: {', '.join(unknown)}")
        if len(set(names)) != len(names):
            raise ValueError("an axis has two training ranges")
        for target in self.targets:
            self.space.validate_point(target.point)
            if not self.trains_on(target.point):
                raise ValueError(
                    f"capsule {target.capsule_id[:12]} lies outside the training ranges, so the "
                    "repair data would not cover it"
                )
        for item in self.held_out:
            self.space.validate_point(item.point)
            if self.trains_on(item.point):
                raise ValueError(
                    f"held-out condition {item.name!r} lies inside the training ranges"
                )
        if len({h.name for h in self.held_out}) != len(self.held_out):
            raise ValueError("two held-out conditions have the same name")
        return self


class RepairLineage(Contract):
    """Where the training data of a repaired checkpoint came from."""

    schema_version: str = SCHEMA_VERSION
    created_at: str
    plan_id: str
    backend: str
    source_data: str = Field(description="Dataset that supplied the demonstrations.")
    source_revision: str | None = None
    method: str = Field(description="How valid examples were made, e.g. 're-rendered images'.")
    capsules: tuple[str, ...]
    examples: int = Field(ge=0)
    clean_fraction: float
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    checkpoint_hash: str | None = Field(default=None, description="SHA-256 of the new weights.")


class GroupKind(str, Enum):
    CAPSULE = "capsule"
    REGION = "region"
    HELD_OUT = "held_out"
    CLEAN = "clean"


class GroupResult(Contract):
    """The two checkpoints on the same episodes."""

    name: str
    kind: GroupKind
    capsule_id: str | None = None
    point: PerturbationPoint
    pairs: int = Field(ge=1)
    base_failures: int = Field(ge=0)
    repaired_failures: int = Field(ge=0)
    fixed: int = Field(ge=0, description="Pairs in which only the old checkpoint failed.")
    broken: int = Field(ge=0, description="Pairs in which only the new checkpoint failed.")
    change: float = Field(description="Change of the failure rate; negative is better.")
    change_low: float
    change_high: float
    p_better: float = Field(description="Exact McNemar, one-sided, after Holm except for clean.")
    p_worse: float = Field(description="Exact McNemar, one-sided, uncorrected.")
    improved: bool = Field(description="The new checkpoint fails clearly less often.")
    worse: bool = Field(description="The new checkpoint fails clearly more often.")
    fixed_episodes: tuple[int, ...] = Field(
        default=(), description="Numbers of the pairs in which only the old checkpoint failed."
    )
    broken_episodes: tuple[int, ...] = Field(
        default=(), description="Numbers of the pairs in which only the new checkpoint failed."
    )


class VerificationVerdict(str, Enum):
    """Only in reports made before ADR 0017."""

    VERIFIED = "verified"
    REGRESSED = "regressed"
    NOT_SHOWN = "not_shown"


class VerificationReport(Contract):
    """The old and the new checkpoint side by side. The team decides what it means."""

    schema_version: str = SCHEMA_VERSION
    created_at: str
    stack: str
    plan_id: str
    plan: RepairPlan
    repaired_policy: PolicyIdentity
    lineage: RepairLineage | None = None
    groups: tuple[GroupResult, ...]
    verdict: VerificationVerdict | None = Field(
        default=None, description="No longer given (ADR 0017); kept for old reports."
    )
    summary: str
