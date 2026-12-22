"""Runs where ManiSkill3 is installed and SAPIEN finds a Vulkan driver (MoltenVK on macOS)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("mani_skill")

from faultline.conformance import check_adapters
from faultline.placeholders import RandomPolicy
from faultline_maniskill.env import ManiskillEnv


@pytest.fixture
def env() -> Iterator[ManiskillEnv]:
    adapter = ManiskillEnv()
    adapter.build(adapter.recipe(None))
    yield adapter
    adapter.close()


def test_environment_does_what_it_claims(env: ManiskillEnv) -> None:
    report = check_adapters(env, RandomPolicy([-1] * 8, [1] * 8, repeat=4), steps=40)
    problems = {c.name: c.detail for c in report.checks if c.status.value in ("fail", "warn")}
    assert set(problems) <= {"model_input_exposed"}, problems


def test_restore_continues_like_the_original(env: ManiskillEnv) -> None:
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, size=(30, 8))
    env.reset(3)
    for action in actions[:10]:
        env.step(action)
    saved = env.snapshot()
    original = [env.step(action).channels for action in actions[10:]]
    env.restore(saved)
    again = [env.step(action).channels for action in actions[10:]]
    for first, second in zip(original, again, strict=True):
        for name in first:
            np.testing.assert_allclose(first[name], second[name], rtol=0, atol=1e-6)
