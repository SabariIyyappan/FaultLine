"""Fix what a repair may train on, and how it will be judged, before training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from pydantic import ValidationError

from faultline.ids import short_id
from faultline.schema import (
    AxisRange,
    HeldOut,
    LifecycleState,
    PerturbationPoint,
    RepairPlan,
    RepairTarget,
    VerificationRule,
)
from faultline.stacks import Stack
from faultline.store.index import CapsuleStore

READY = (LifecycleState.PROMOTED, LifecycleState.REPAIRED, LifecycleState.REGRESSED)


class RepairPlanError(ValueError):
    """The capsules, ranges, or held-out conditions do not make a valid plan."""


def make_plan(
    stack: Stack,
    store: CapsuleStore,
    refs: Sequence[str],
    *,
    ranges: Mapping[str, tuple[float, float]],
    held_out: Mapping[str, PerturbationPoint] | None = None,
    clean_fraction: float = 0.5,
    episodes: int = 40,
    base_seed: int = 2_000_000,
    rule: VerificationRule | None = None,
) -> RepairPlan:
    """A plan for repairing the promoted capsules ``refs`` on ``stack``."""
    space = stack.env.perturbation_space()
    if space is None:
        raise RepairPlanError(f"stack {stack.name!r} has no perturbations to repair")
    targets: list[RepairTarget] = []
    budgets: set[int] = set()
    for ref in refs:
        capsule = store.get(ref)
        m, name = capsule.manifest, short_id(capsule.capsule_id)
        state = store.state(capsule.capsule_id)
        if state not in READY:
            raise RepairPlanError(f"{name} is {state.value}; promote it first")
        if m.episode.seed is None or m.episode.max_steps is None:
            raise RepairPlanError(f"{name} has no recorded seed or step budget")
        point = m.perturbation_point or space.nominal_point()
        if all(v == space.axis(k).nominal for k, v in point.values.items()):
            raise RepairPlanError(
                f"{name} fails without a perturbation, so it needs demonstrations of its own scene"
            )
        if m.policy.checkpoint != stack.policy.identity().checkpoint:
            raise RepairPlanError(f"{name} was recorded with another checkpoint")
        budgets.add(m.episode.max_steps)
        targets.append(
            RepairTarget(
                capsule_id=capsule.capsule_id,
                failure_mode=str(m.outcome.failure_mode),
                seed=m.episode.seed,
                initial_state_id=m.episode.initial_state_id,
                point=point,
            )
        )
    if len(budgets) != 1:
        raise RepairPlanError("the capsules have different step budgets")
    try:
        return RepairPlan(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            stack=stack.name,
            base_policy=stack.policy.identity(),
            env_identity=stack.env.identity().model_copy(
                update={"env_seed": None, "initial_state_id": None}
            ),
            space=space,
            targets=tuple(targets),
            training_ranges=tuple(
                AxisRange(axis=axis, low=low, high=high) for axis, (low, high) in ranges.items()
            ),
            held_out=tuple(HeldOut(name=n, point=p) for n, p in (held_out or {}).items()),
            clean_fraction=clean_fraction,
            episodes=episodes,
            base_seed=base_seed,
            max_steps=budgets.pop(),
            rule=rule or VerificationRule(),
        )
    except ValidationError as error:
        raise RepairPlanError("; ".join(e["msg"] for e in error.errors())) from error
