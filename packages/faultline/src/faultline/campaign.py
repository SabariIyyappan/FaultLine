"""Build episode lists for capture campaigns."""

from __future__ import annotations

from collections.abc import Sequence

from faultline.adapters import EpisodeSpec
from faultline.schema import PerturbationPoint, PerturbationValue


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
