"""Build episode lists for capture campaigns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from faultline.adapters import EpisodeSpec
from faultline.schema import (
    AxisKind,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
    PerturbationValue,
)


def parse_perturbations(items: Sequence[str]) -> PerturbationPoint | None:
    """Parse ``["camera_yaw=5", "light=dim"]`` into a point; numbers become floats."""
    values: dict[str, PerturbationValue] = {}
    for item in items:
        name, sep, raw = item.partition("=")
        if not sep or not name:
            raise ValueError(f"expected NAME=VALUE, got {item!r}")
        try:
            values[name.strip()] = float(raw)
        except ValueError:
            values[name.strip()] = raw.strip()
    return PerturbationPoint(values=values) if values else None


def episode_specs(
    *,
    count: int,
    base_seed: int,
    max_steps: int,
    initial_state_ids: Sequence[str] = (),
    point: PerturbationPoint | None = None,
    prefix: str = "ep",
) -> list[EpisodeSpec]:
    """``count`` episodes with consecutive seeds, cycling through the given initial states."""
    return [
        EpisodeSpec(
            episode_id=f"{prefix}-{i:05d}",
            seed=base_seed + i,
            initial_state_id=initial_state_ids[i % len(initial_state_ids)]
            if initial_state_ids
            else None,
            perturbation_point=point,
            max_steps=max_steps,
        )
        for i in range(count)
    ]


def _bounds(axis: PerturbationAxis) -> tuple[float, float]:
    if axis.low is None or axis.high is None:
        raise ValueError(f"numeric axis {axis.name!r} has no bounds")
    return axis.low, axis.high


def sample_points(
    space: PerturbationSpace, count: int, rng: np.random.Generator
) -> list[PerturbationPoint]:
    """Independent uniform samples of every axis (the simplest bounded perturbation producer)."""
    points: list[PerturbationPoint] = []
    for _ in range(count):
        values: dict[str, PerturbationValue] = {}
        for axis in space.axes:
            if axis.kind is AxisKind.CATEGORICAL:
                choices = axis.choices or ()
                values[axis.name] = choices[int(rng.integers(len(choices)))]
            elif axis.kind is AxisKind.DISCRETE:
                low, high = _bounds(axis)
                values[axis.name] = int(rng.integers(int(low), int(high) + 1))
            else:
                low, high = _bounds(axis)
                values[axis.name] = float(rng.uniform(low, high))
        points.append(PerturbationPoint(values=values))
    return points
