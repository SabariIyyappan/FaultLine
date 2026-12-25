"""Minimization reports (ADR 0014)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from faultline.schema._base import SCHEMA_VERSION, Contract
from faultline.schema.perturbation import PerturbationPoint
from faultline.schema.validation import ValidationRule, ValidationVerdict


class MinimizationStatus(str, Enum):
    MINIMIZED = "minimized"
    ALREADY_MINIMAL = "already_minimal"
    NOT_CONFIRMED = "not_confirmed"
    """A smaller condition was found, but its independent validation did not confirm it."""


class MinimizationStep(Contract):
    """One smaller condition that was tried."""

    axis: str
    action: str = Field(description="'remove' or 'shrink'.")
    point: PerturbationPoint
    hits: int = Field(ge=0)
    attempts: int = Field(ge=1)
    verdict: ValidationVerdict
    accepted: bool


class MinimizationReport(Contract):
    """How a confirmed failure was reduced to a smaller condition."""

    schema_version: str = SCHEMA_VERSION
    created_at: str
    stack: str | None
    capsule_id: str
    status: MinimizationStatus
    child_id: str | None = Field(default=None, description="Capsule of the smaller condition.")
    child_verdict: ValidationVerdict | None = None
    child_validation: str | None = Field(default=None, description="ID of its ValidationReport.")
    rule: ValidationRule
    baseline_ref: str
    threshold: float
    original: PerturbationPoint
    minimized: PerturbationPoint
    steps: tuple[MinimizationStep, ...]
    rollouts: int = Field(ge=0, description="Reruns the search used, without the final validation.")
    budget: int = Field(ge=1)
    budget_exhausted: bool = False
    summary: str
