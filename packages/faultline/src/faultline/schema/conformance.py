"""Adapter conformance report (plan section 12.6)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from faultline.schema._base import SCHEMA_VERSION, Contract
from faultline.schema.capabilities import Capabilities
from faultline.schema.identity import EnvIdentity, PolicyIdentity


class CheckStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    WARN = "warn"
    SKIP = "skip"


class CheckResult(Contract):
    name: str
    status: CheckStatus
    detail: str = ""
    measures: tuple[str, ...] = Field(
        default=(),
        description="Capability flags (e.g. 'env.snapshot_restore') this check measures.",
    )


class ConformanceReport(Contract):
    """What an adapter pair actually does, as opposed to what it declares."""

    schema_version: str = SCHEMA_VERSION
    faultline_version: str
    created_at: str
    stack: str | None
    env_identity: EnvIdentity
    policy_identity: PolicyIdentity
    declared: Capabilities
    measured: Capabilities = Field(
        description="Declared capabilities that passed their checks; never exceeds 'declared'."
    )
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(c.status is not CheckStatus.FAIL for c in self.checks)
