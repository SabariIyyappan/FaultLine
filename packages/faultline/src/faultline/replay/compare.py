"""Compare two traces channel by channel and classify the reproduction level (plan section 6)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from faultline.schema import ChannelSpec, ReproductionLevel
from faultline.trace import Trace


@dataclass(frozen=True)
class ChannelCheck:
    """How one channel compared across all aligned steps (or inferences)."""

    name: str
    tolerance: float
    trajectory_tolerance: float | None
    max_error: float
    first_violation: int | None
    """Index of the first aligned step/inference exceeding ``tolerance``."""
    first_trajectory_violation: int | None

    @property
    def within_tolerance(self) -> bool:
        return self.first_violation is None

    @property
    def within_trajectory_tolerance(self) -> bool:
        return self.trajectory_tolerance is not None and self.first_trajectory_violation is None


@dataclass(frozen=True)
class Comparison:
    original_steps: int
    replay_steps: int
    outcome_match: bool
    failure_mode_match: bool
    env: Mapping[str, ChannelCheck]
    policy: Mapping[str, ChannelCheck]

    @property
    def length_match(self) -> bool:
        return self.original_steps == self.replay_steps

    def all_within_tolerance(self) -> bool:
        return all(c.within_tolerance for c in (*self.env.values(), *self.policy.values()))

    def trajectory_within_tolerance(self) -> bool:
        trajectory = [c for c in self.env.values() if c.trajectory_tolerance is not None]
        return bool(trajectory) and all(c.within_trajectory_tolerance for c in trajectory)


def _error(a: NDArray[np.float64] | None, b: NDArray[np.float64] | None) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else math.inf
    if a.shape != b.shape:
        return math.inf
    if a.size == 0:
        return 0.0
    return float(np.abs(a - b).max())


def _check(
    spec: ChannelSpec,
    errors: Sequence[float],
    tolerance: float,
) -> ChannelCheck:
    trajectory = spec.trajectory_tolerance
    first = next((i for i, e in enumerate(errors) if e > tolerance), None)
    first_traj = (
        next((i for i, e in enumerate(errors) if e > trajectory), None)
        if trajectory is not None
        else None
    )
    return ChannelCheck(
        name=spec.name,
        tolerance=tolerance,
        trajectory_tolerance=trajectory,
        max_error=max(errors, default=0.0),
        first_violation=first,
        first_trajectory_violation=first_traj,
    )


def channel_errors(original: Trace, replay: Trace, spec: ChannelSpec) -> list[float]:
    """Per-step (env) or per-inference (policy) max absolute error of one channel."""
    if spec.side == "policy":
        count = min(len(original.inference), len(replay.inference))
        return [
            _error(original.policy_channel(i, spec.name), replay.policy_channel(i, spec.name))
            for i in range(count)
        ]
    count = min(len(original.steps), len(replay.steps))
    return [
        _error(original.env_channel(i, spec.name), replay.env_channel(i, spec.name))
        for i in range(count)
    ]


def compare_traces(
    original: Trace,
    replay: Trace,
    channels: Sequence[ChannelSpec],
    *,
    tolerances: Mapping[str, float] | None = None,
    include_policy: bool = True,
) -> Comparison:
    """Compare ``replay`` against ``original`` on every declared channel."""
    tolerances = tolerances or {}
    env: dict[str, ChannelCheck] = {}
    policy: dict[str, ChannelCheck] = {}
    for spec in channels:
        if spec.side == "policy" and not include_policy:
            continue
        tolerance = tolerances.get(spec.name, spec.default_tolerance)
        check = _check(spec, channel_errors(original, replay, spec), tolerance)
        (policy if spec.side == "policy" else env)[spec.name] = check
    return Comparison(
        original_steps=len(original.steps),
        replay_steps=len(replay.steps),
        outcome_match=original.success == replay.success,
        failure_mode_match=original.failure_mode == replay.failure_mode,
        env=env,
        policy=policy,
    )


def classify(comparison: Comparison) -> ReproductionLevel:
    """Strongest level a single deterministic replay reached (before capability capping)."""
    if not (comparison.outcome_match and comparison.failure_mode_match):
        return ReproductionLevel.NOT_REPRODUCED
    if comparison.length_match and comparison.all_within_tolerance():
        return ReproductionLevel.EXACT_EXECUTION_REPLAY
    if comparison.length_match and comparison.trajectory_within_tolerance():
        return ReproductionLevel.TRAJECTORY_REPLAY
    return ReproductionLevel.NOT_REPRODUCED
