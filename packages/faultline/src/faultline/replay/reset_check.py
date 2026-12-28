"""Check the environment's own reset, which restoring a snapshot would hide (ADR 0011).

Two comparisons, because they catch different faults. A reset that leaves state behind is correct on
a new scene, so it only shows after some steps. A reset that starts somewhere else shows against the
capsule's saved state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faultline.adapters import Array, EnvAdapter, Observation
from faultline.replay.engine import prepare
from faultline.schema import (
    ConstructionRecipe,
    EnvIdentity,
    ResetCheck,
    ResetComparison,
    ResetDifference,
    ResetStatus,
)
from faultline.store.capsule import LoadedCapsule

MIN_TOLERANCE = 1e-9
MARGIN = 10.0
"""A difference must exceed this many times the variation between resets on new scenes."""
MAX_STEPS = 50
"""Steps taken before the second reset; enough to move the robot and the gripper."""
OBSERVATION = "observation."

State = Mapping[str, NDArray[Any]]


def _error(a: NDArray[Any] | None, b: NDArray[Any] | None) -> float:
    """Max absolute difference; infinite if the values cannot be subtracted."""
    if a is None or b is None or a.shape != b.shape:
        return math.inf
    if a.dtype.kind in "USO" or b.dtype.kind in "USO":
        return 0.0 if a.tolist() == b.tolist() else math.inf
    if not a.size:
        return 0.0
    left, right = a.astype(np.float64), b.astype(np.float64)
    # Equal entries first, so that matching NaN or infinite values count as equal.
    same = (left == right) | (np.isnan(left) & np.isnan(right))
    if bool(same.all()):
        return 0.0
    error = float(np.abs(left - right)[~same].max())
    return error if math.isfinite(error) else math.inf


def _errors(a: State, b: State) -> dict[str, float]:
    return {name: _error(a.get(name), b.get(name)) for name in sorted({*a, *b})}


def _differences(a: State, b: State, variation: Mapping[str, float]) -> tuple[ResetDifference, ...]:
    found: list[ResetDifference] = []
    for name, error in _errors(a, b).items():
        tolerance = max(MIN_TOLERANCE, MARGIN * variation.get(name, 0.0))
        if error > tolerance:
            found.append(
                ResetDifference(
                    name=name,
                    error=error if math.isfinite(error) else None,
                    tolerance=tolerance if math.isfinite(tolerance) else MIN_TOLERANCE,
                )
            )
    return tuple(found)


def _compared(differences: tuple[ResetDifference, ...]) -> ResetComparison:
    status = ResetStatus.DIFFERENT if differences else ResetStatus.CONSISTENT
    return ResetComparison(status=status, differences=differences)


def _not_checked(reason: str) -> ResetComparison:
    return ResetComparison(status=ResetStatus.NOT_CHECKED, reason=reason)


def _start(env: EnvAdapter, observation: Observation) -> State:
    """Everything known about the scene right after a reset, copied."""
    state = {f"{OBSERVATION}{k}": np.array(v) for k, v in observation.arrays.items()}
    if env.capabilities().snapshot_restore:
        state.update({k: np.array(v) for k, v in env.snapshot().items()})
    return state


def compare_after_use(
    env: EnvAdapter,
    recipe: ConstructionRecipe,
    *,
    seed: int,
    initial_state_id: str | None,
    actions: Sequence[Array],
    draws: Sequence[Array | None] = (),
) -> tuple[ResetComparison, tuple[State, Mapping[str, float]]]:
    """Compare a reset on a new scene with a reset after ``actions``.

    Also returns the state on the new scene and how much each entry varies between new scenes.
    Closes and rebuilds the environment.
    """

    def on_new_scene() -> State:
        env.close()
        env.build(recipe)
        return _start(env, env.reset(seed, initial_state_id))

    first, second = on_new_scene(), on_new_scene()
    variation = _errors(first, second)
    for i, action in enumerate(actions[:MAX_STEPS]):
        if env.step(action, draws[i] if i < len(draws) else None).done:
            break
    env.build(recipe)  # as the rollout loop does before every episode
    used = _start(env, env.reset(seed, initial_state_id))
    return _compared(_differences(second, used, variation)), (first, variation)


def _setup_changes(then: EnvIdentity, now: EnvIdentity) -> tuple[str, ...]:
    changes = [
        f"{name} {then.versions.get(name, 'absent')} -> {now.versions.get(name, 'absent')}"
        for name in sorted({*then.versions, *now.versions})
        if then.versions.get(name) != now.versions.get(name)
    ]
    ignored = {"versions", "env_seed", "initial_state_id"}
    before, after = then.model_dump(mode="json"), now.model_dump(mode="json")
    changes += [
        f"{name} {before[name]} -> {after[name]}"
        for name in before
        if name not in ignored and before[name] != after[name]
    ]
    return tuple(changes)


def _compare_saved(
    capsule: LoadedCapsule, fresh: State, variation: Mapping[str, float]
) -> ResetComparison:
    start_step = capsule.manifest.episode.start_step
    if start_step != 0:
        return _not_checked(f"the recording starts at step {start_step}, not at the reset")
    saved = prepare(capsule).snapshot
    if saved is None:
        return _not_checked("no simulator snapshot was recorded")
    current = {k: v for k, v in fresh.items() if not k.startswith(OBSERVATION)}
    if not current:
        return _not_checked("the environment does not support snapshots here")
    if {k: v.shape for k, v in saved.items()} != {k: v.shape for k, v in current.items()}:
        return _not_checked("the environment now saves its state with other contents or shapes")
    return _compared(_differences(saved, current, variation))


def describe(differences: Sequence[ResetDifference], limit: int = 3) -> str:
    """The largest differences, in words."""
    ranked = sorted(differences, key=lambda d: -(math.inf if d.error is None else d.error))
    parts = [
        f"{d.name} (max error {d.error:.3g})"
        if d.error is not None
        else f"{d.name} (not comparable)"
        for d in ranked[:limit]
    ]
    more = len(ranked) - limit
    return ", ".join(parts) + (f", and {more} more" if more > 0 else "")


def _summary(after_use: ResetComparison, saved: ResetComparison, changes: tuple[str, ...]) -> str:
    parts: list[str] = []
    if after_use.status is ResetStatus.DIFFERENT:
        parts.append(
            "Reset problem: a reset after some steps differs from a reset on a new scene, so one "
            f"episode affects the next. Differs in {describe(after_use.differences)}."
        )
    if saved.status is ResetStatus.DIFFERENT:
        differs = f"Differs in {describe(saved.differences)}."
        if changes:
            parts.append(
                "Reset check: the environment's reset no longer gives exactly the capsule's saved "
                f"start. {differs} The setup changed since capture ({'; '.join(changes)}), which "
                "may be the reason."
            )
        else:
            parts.append(
                "Reset problem: the environment's reset does not give the capsule's saved start. "
                + differs
            )
    reasons = list(dict.fromkeys(c.reason for c in (after_use, saved) if c.reason))
    if not parts and not reasons:
        return "Reset check: the environment's own reset gives the saved start, also after use."
    if not parts and after_use.status is ResetStatus.CONSISTENT:
        parts.append("Reset check: a reset gives the same start on a new scene and after use.")
    if reasons:
        parts.append(f"Reset not fully checked: {'; '.join(reasons)}.")
    return " ".join(parts)


def check_capsule_reset(env: EnvAdapter, capsule: LoadedCapsule) -> ResetCheck:
    """Check ``env``'s reset from the capsule's seed. Closes and rebuilds the environment."""
    manifest = capsule.manifest
    episode = manifest.episode
    changes: tuple[str, ...] = ()
    if episode.seed is None:
        after_use = saved = _not_checked("no environment seed was recorded")
    else:
        prepared = prepare(capsule)
        try:
            after_use, (fresh, variation) = compare_after_use(
                env,
                manifest.recipe,
                seed=episode.seed,
                initial_state_id=episode.initial_state_id,
                actions=prepared.actions,
                draws=prepared.draws,
            )
        except Exception as error:  # an adapter fault must not discard the finished diagnosis
            after_use = saved = _not_checked(f"{type(error).__name__}: {error}")
        else:
            saved = _compare_saved(capsule, fresh, variation)
            changes = _setup_changes(manifest.env, env.identity())
            if not prepared.actions:
                after_use = _not_checked("no actions were recorded")
    return ResetCheck(
        after_use=after_use,
        saved_start=saved,
        setup_changes=changes,
        summary=_summary(after_use, saved, changes),
    )
