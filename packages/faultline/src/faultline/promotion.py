"""Turn confirmed failures into named regression cases (ADR 0014)."""

from __future__ import annotations

from faultline.ids import short_id, validate_alias
from faultline.schema import LifecycleState
from faultline.store.errors import CapsuleNotFoundError
from faultline.store.index import CapsuleStore

ACTOR = "faultline promote"


class PromotionError(RuntimeError):
    """The capsule or the name cannot be used for a regression case."""


def promote_capsule(store: CapsuleStore, ref: str, name: str) -> str:
    """Name a confirmed capsule and mark it promoted. Returns its ID."""
    capsule_id = store.resolve(ref)
    validate_alias(name)
    try:
        holder = store.resolve(name)
    except CapsuleNotFoundError:
        holder = capsule_id
    if holder != capsule_id:
        raise PromotionError(f"the name {name!r} already belongs to {short_id(holder)}")
    state = store.state(capsule_id)
    for child in store.children(capsule_id):
        if store.state(child) in (LifecycleState.CONFIRMED, LifecycleState.PROMOTED):
            raise PromotionError(
                f"{short_id(capsule_id)} has a confirmed smaller condition; promote "
                f"{short_id(child)} instead"
            )
    if state not in (LifecycleState.CONFIRMED, LifecycleState.MINIMIZED):
        raise PromotionError(
            f"cannot promote {short_id(capsule_id)}: it is {state.value}, not confirmed"
        )
    store.set_alias(capsule_id, name)
    store.transition(
        capsule_id,
        LifecycleState.PROMOTED,
        actor=ACTOR,
        evidence={"name": name, "summary": f"regression case {name!r}"},
    )
    return capsule_id
