"""Runs where gym-pusht is installed; needs neither LeRobot nor a GPU."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("gym_pusht")

from faultline.conformance import check_adapters
from faultline.placeholders import RandomPolicy
from faultline.schema import PerturbationPoint
from faultline_pusht.env import PushtEnv
from faultline_pusht.perturbations import PERTURBATION_SPACE, perturb_image


@pytest.fixture
def env() -> Iterator[PushtEnv]:
    adapter = PushtEnv()
    adapter.build(adapter.recipe(None))
    yield adapter
    adapter.close()


def test_environment_does_what_it_claims_during_contact(env: PushtEnv) -> None:
    report = check_adapters(env, RandomPolicy([0, 0], [512, 512], repeat=8), steps=150)
    problems = {c.name: c.detail for c in report.checks if c.status.value in ("fail", "warn")}
    assert set(problems) <= {"model_input_exposed"}, problems  # the stand-in has no model input


def test_restore_refuses_a_state_the_actions_do_not_reproduce(env: PushtEnv) -> None:
    env.reset(3)
    env.step(np.array([200.0, 200.0]))
    snapshot = dict(env.snapshot())
    snapshot["expected_block_position"] = snapshot["expected_block_position"] + 1.0
    with pytest.raises(RuntimeError, match="does not repeat"):
        env.restore(snapshot)


def test_observation_holds_the_last_two_frames(env: PushtEnv) -> None:
    first = env.reset(3).arrays["agent_pos"]
    assert np.array_equal(first[0], first[1])
    second = env.step(np.array([200.0, 200.0])).observation.arrays["agent_pos"]
    assert np.array_equal(second[0], first[1])
    assert not np.array_equal(second[0], second[1])


def test_perturbations_change_only_the_image(env: PushtEnv) -> None:
    clean = env.recipe(None)
    assert env.recipe(PERTURBATION_SPACE.nominal_point()) == clean
    action = np.array([200.0, 200.0])
    env.reset(3)
    before = env.step(action)
    dim = env.recipe(PerturbationPoint(values={"brightness": 0.5}))
    assert dim.params == {**clean.params, "brightness": 0.5}
    env.build(dim)
    env.reset(3)
    after = env.step(action)
    for name, value in before.channels.items():
        np.testing.assert_array_equal(after.channels[name], value)
    seen, original = (o.observation.arrays["pixels"] for o in (after, before))
    np.testing.assert_array_equal(seen, perturb_image(original, {"brightness": 0.5}))
    assert not np.array_equal(seen, original)
    env.build(clean)
    env.reset(3)
    np.testing.assert_array_equal(env.step(action).observation.arrays["pixels"], original)
