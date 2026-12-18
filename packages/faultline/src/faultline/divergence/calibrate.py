"""Measure per-channel noise floors and derive tolerances (plan section 4.4)."""

from __future__ import annotations

import platform
from collections.abc import Sequence
from datetime import datetime, timezone

import numpy as np

from faultline.adapters import EpisodeSpec
from faultline.divergence.locate import EXECUTED_ACTION, value_error
from faultline.rollout import RolloutControl, rollout
from faultline.schema import Calibration, ChannelCalibration, VerificationMode
from faultline.stacks import Stack
from faultline.trace import Trace, TraceRecorder


def _floors(original: Trace, replay: Trace, stack: Stack) -> dict[str, float]:
    floors: dict[str, float] = {}

    def bump(name: str, error: float) -> None:
        floors[name] = max(floors.get(name, 0.0), error)

    steps = min(len(original.steps), len(replay.steps))
    for i in range(steps):
        bump(
            EXECUTED_ACTION,
            value_error(
                np.asarray(original.steps[i].executed_action, dtype=np.float64),
                np.asarray(replay.steps[i].executed_action, dtype=np.float64),
            ),
        )
        for spec in stack.env.channels():
            bump(
                spec.name,
                value_error(original.env_channel(i, spec.name), replay.env_channel(i, spec.name)),
            )
    for j in range(min(len(original.inference), len(replay.inference))):
        for spec in stack.policy.channels():
            bump(
                spec.name,
                value_error(
                    original.policy_channel(j, spec.name), replay.policy_channel(j, spec.name)
                ),
            )
        chunk_o = original.inference[j].key.chunk_index
        chunk_r = replay.inference[j].key.chunk_index
        o_obs, r_obs = original.observations.get(chunk_o), replay.observations.get(chunk_r)
        if o_obs is not None and r_obs is not None:
            for key, value in o_obs.arrays.items():
                other = r_obs.arrays.get(key)
                bump(
                    key,
                    value_error(
                        np.asarray(value, dtype=np.float64),
                        None if other is None else np.asarray(other, dtype=np.float64),
                    ),
                )
    return floors


def calibrate(
    stack: Stack,
    specs: Sequence[EpisodeSpec],
    *,
    margin: float = 10.0,
    min_tolerance: float = 0.0,
    verification_mode: VerificationMode = VerificationMode.DEFAULT,
) -> Calibration:
    """Run each episode, replay it faithfully, and turn the observed noise into tolerances.

    A faithful replay restores the recorded starting snapshot and recipe and reuses the recorded
    stochastic input and perturbation draws, so any difference is irreducible platform noise.
    Tolerance per channel is ``max(noise_floor * margin, min_tolerance)``.
    """
    if not specs:
        raise ValueError("calibration needs at least one episode")
    if margin < 1.0:
        raise ValueError("margin must be at least 1")
    floors: dict[str, float] = {}
    for spec in specs:
        first = TraceRecorder()
        rollout(stack.env, stack.policy, spec, first, eval_id="calibration")
        original = first.trace
        draws = [
            np.asarray(s.perturbation_draws, dtype=np.float64) if s.perturbation_draws else None
            for s in original.steps
        ]
        second = TraceRecorder()
        rollout(
            stack.env,
            stack.policy,
            spec,
            second,
            eval_id="calibration",
            control=RolloutControl(
                recipe=original.recipe,
                initial_snapshot=original.initial_snapshot,
                stochastic_input=original.stochastic.get,
                perturbation_draws=lambda i, d=draws: d[i] if i < len(d) else None,
            ),
        )
        for name, value in _floors(original, second.trace, stack).items():
            floors[name] = max(floors.get(name, 0.0), value)

    env_identity = stack.env.identity()
    policy_identity = stack.policy.identity()
    return Calibration(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stack=stack.name,
        env_versions=dict(env_identity.versions),
        policy_versions=dict(policy_identity.versions),
        platform={
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        verification_mode=verification_mode.value,
        episodes=len(specs),
        margin=margin,
        min_tolerance=min_tolerance,
        channels={
            name: ChannelCalibration(
                noise_floor=floor, tolerance=max(floor * margin, min_tolerance)
            )
            for name, floor in sorted(floors.items())
        },
    )
