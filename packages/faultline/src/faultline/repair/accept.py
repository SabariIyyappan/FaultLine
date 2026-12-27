"""Record a team's decision that a failure is fixed (ADR 0017)."""

from __future__ import annotations

from pydantic import JsonValue

from faultline.ids import short_id
from faultline.schema import GroupKind, GroupResult, LifecycleState
from faultline.store.index import CapsuleStore

ACTOR = "faultline accept"


class AcceptError(RuntimeError):
    """There is no comparison that this decision could rest on."""


def accept_fix(store: CapsuleStore, ref: str, *, note: str | None = None) -> GroupResult:
    """Accept the latest comparison of ``ref``, so that `faultline gate` guards the fix."""
    capsule_id = store.resolve(ref)
    state = store.state(capsule_id)
    if state is not LifecycleState.REPAIRED:
        raise AcceptError(
            f"{short_id(capsule_id)} is {state.value}; compare a new checkpoint with "
            "`faultline verify` first"
        )
    evidence = store.history(capsule_id)[-1].evidence
    report = store.get_verification(str(evidence["verification"]))
    group = next(
        g for g in report.groups if g.kind is GroupKind.CAPSULE and g.capsule_id == capsule_id
    )
    if group.repaired_failures >= group.base_failures:
        raise AcceptError(
            f"the new checkpoint failed this case {group.repaired_failures} times and the old one "
            f"{group.base_failures} times of {group.pairs}, so there is no fix to guard"
        )
    accepted: dict[str, JsonValue] = {**evidence}
    if note:
        accepted["note"] = note
    store.transition(capsule_id, LifecycleState.VERIFIED, actor=ACTOR, evidence=accepted)
    return group
