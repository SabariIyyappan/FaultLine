"""Capsule lifecycle state machine (plan section 4.2)."""

from __future__ import annotations

from enum import Enum


class LifecycleState(str, Enum):
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    REJECTED = "rejected"
    FLAKY = "flaky"
    CONFIRMED = "confirmed"
    MINIMIZED = "minimized"
    PROMOTED = "promoted"
    REPAIRED = "repaired"
    VERIFIED = "verified"
    REGRESSED = "regressed"
    RETIRED = "retired"


_S = LifecycleState

ALLOWED_TRANSITIONS: dict[LifecycleState, frozenset[LifecycleState]] = {
    _S.CANDIDATE: frozenset({_S.VALIDATED, _S.REJECTED, _S.FLAKY}),
    _S.VALIDATED: frozenset({_S.CONFIRMED, _S.REJECTED}),
    _S.FLAKY: frozenset({_S.VALIDATED, _S.REJECTED}),
    _S.REJECTED: frozenset(),
    _S.CONFIRMED: frozenset({_S.MINIMIZED, _S.PROMOTED, _S.RETIRED}),
    _S.MINIMIZED: frozenset({_S.PROMOTED, _S.RETIRED}),
    _S.PROMOTED: frozenset({_S.REPAIRED, _S.RETIRED}),
    # Compared again, perhaps with another checkpoint.
    _S.REPAIRED: frozenset({_S.REPAIRED, _S.VERIFIED, _S.REGRESSED, _S.RETIRED}),
    _S.VERIFIED: frozenset({_S.REGRESSED, _S.RETIRED}),
    _S.REGRESSED: frozenset({_S.REPAIRED, _S.RETIRED}),
    _S.RETIRED: frozenset(),
}


def can_transition(current: LifecycleState, target: LifecycleState) -> bool:
    return target in ALLOWED_TRANSITIONS[current]


class InvalidTransitionError(ValueError):
    def __init__(self, current: LifecycleState, target: LifecycleState) -> None:
        super().__init__(f"cannot move capsule from {current.value!r} to {target.value!r}")
        self.current = current
        self.target = target
