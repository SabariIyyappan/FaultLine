"""Tests for the parts of faultline-lerobot that do not need torch or lerobot installed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from faultline_lerobot.batch import revision_from_snapshot, standard_normal_noise, to_policy_arrays


def test_policy_arrays_match_lerobot_eval_layout() -> None:
    image = np.full((4, 6, 3), 255, dtype=np.uint8)
    batch = to_policy_arrays({"image": image, "image2": image, "state": np.arange(8.0)})
    assert batch["observation.images.image"].shape == (1, 3, 4, 6)
    assert batch["observation.images.image"].dtype == np.float32
    assert np.allclose(batch["observation.images.image"], 1.0)
    assert batch["observation.state"].shape == (1, 8)
    assert batch["observation.state"].dtype == np.float32


def test_policy_arrays_require_every_mapped_observation() -> None:
    with pytest.raises(KeyError, match="image2"):
        to_policy_arrays({"image": np.zeros((2, 2, 3), np.uint8), "state": np.zeros(8)})


def test_revision_is_read_from_hub_cache_snapshots() -> None:
    sha = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
    assert revision_from_snapshot(Path(f"/cache/models--x/snapshots/{sha}")) == sha
    assert revision_from_snapshot(Path("/checkpoints/my-policy")) is None


def test_noise_is_reproducible_from_the_generator() -> None:
    first = standard_normal_noise(np.random.default_rng(3), 50, 32)
    second = standard_normal_noise(np.random.default_rng(3), 50, 32)
    assert first.shape == (50, 32)
    assert first.dtype == np.float32
    assert np.array_equal(first, second)
