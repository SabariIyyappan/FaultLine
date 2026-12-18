"""Pure helpers shared by the adapter: no torch or lerobot imports."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_OBSERVATION_KEYS: Mapping[str, str] = {
    "image": "observation.images.image",
    "image2": "observation.images.image2",
    "state": "observation.state",
}
"""FaultLine observation array -> LeRobot observation feature."""


def revision_from_snapshot(path: Path) -> str | None:
    """The commit hash of a Hugging Face cache snapshot directory (``.../snapshots/<sha>``)."""
    if path.parent.name == "snapshots" and len(path.name) == 40:
        int(path.name, 16)
        return path.name
    return None


def to_policy_arrays(
    arrays: Mapping[str, NDArray[Any]], keys: Mapping[str, str] = DEFAULT_OBSERVATION_KEYS
) -> dict[str, NDArray[Any]]:
    """Batch-of-one arrays in LeRobot layout: uint8 HWC images become float32 CHW in [0, 1].

    This is what ``lerobot.envs.utils.prepare_canonical_observation`` produces in evaluation.
    """
    batch: dict[str, NDArray[Any]] = {}
    for name, feature in keys.items():
        if name not in arrays:
            raise KeyError(f"observation has no {name!r} array (needed for {feature!r})")
        value = np.asarray(arrays[name])
        if value.dtype == np.uint8 and value.ndim == 3:
            value = np.ascontiguousarray(value.transpose(2, 0, 1)).astype(np.float32) / 255.0
        else:
            value = value.astype(np.float32)
        batch[feature] = value[np.newaxis]
    return batch


def standard_normal_noise(
    rng: np.random.Generator, chunk_size: int, action_dim: int
) -> NDArray[np.float32]:
    """Flow-matching noise with the distribution LeRobot samples internally, from our generator."""
    return rng.standard_normal((chunk_size, action_dim)).astype(np.float32)
