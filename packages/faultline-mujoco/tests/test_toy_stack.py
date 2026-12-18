from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from faultline.adapters import EnvAdapter, EpisodeSpec, PolicyAdapter
from faultline.rollout import NullObserver, rollout
from faultline.schema import PerturbationPoint
from faultline.stacks import available_stacks, load_stack
from faultline_mujoco.env import ToyPushEnv
from faultline_mujoco.policy import ToyVisionPolicy


@pytest.fixture
def env() -> Iterator[ToyPushEnv]:
    # Close renderers deterministically: leaving GL contexts to the garbage collector has caused
    # one unexplained corrupted render on headless EGL in CI.
    environment = ToyPushEnv()
    environment.build(environment.recipe(None))
    yield environment
    environment.close()


def test_adapters_satisfy_protocols() -> None:
    assert isinstance(ToyPushEnv(), EnvAdapter)
    assert isinstance(ToyVisionPolicy(), PolicyAdapter)


def test_stack_is_discoverable() -> None:
    assert "mujoco-toy" in available_stacks()
    stack = load_stack("mujoco-toy")
    assert stack.max_steps == 150
    stack.close()


def test_recipe_is_deterministic_and_validated(env: ToyPushEnv) -> None:
    a = env.recipe(PerturbationPoint(values={"camera_yaw": 5.0}))
    b = env.recipe(PerturbationPoint(values={"camera_yaw": 5.0}))
    assert a == b
    assert a.model_hash != env.recipe(None).model_hash
    with pytest.raises(ValueError, match="out of bounds"):
        env.recipe(PerturbationPoint(values={"camera_yaw": 90.0}))


def test_snapshot_restore_is_exact(env: ToyPushEnv) -> None:
    env.reset(seed=4, initial_state_id="init-2")
    actions = np.random.default_rng(0).uniform(-1, 1, (30, 2))
    for action in actions[:10]:
        env.step(action)
    snapshot = env.snapshot()
    first = [env.step(a) for a in actions[10:]]
    env.restore(snapshot)
    second = [env.step(a) for a in actions[10:]]
    for x, y in zip(first, second, strict=True):
        np.testing.assert_array_equal(x.channels["sim_state"], y.channels["sim_state"])
        np.testing.assert_array_equal(x.observation.arrays["image"], y.observation.arrays["image"])


def test_supplied_draws_reproduce_observation_noise() -> None:
    noisy = ToyPushEnv()
    noisy.build(noisy.recipe(PerturbationPoint(values={"obs_noise_std": 30.0})))
    noisy.reset(seed=1, initial_state_id="init-0")
    a = noisy.step(np.zeros(2))
    noisy.reset(seed=2, initial_state_id="init-0")
    b = noisy.step(np.zeros(2), a.perturbation_draws)
    noisy.close()
    np.testing.assert_array_equal(a.observation.arrays["image"], b.observation.arrays["image"])


def test_policy_perceives_block_nominally(env: ToyPushEnv) -> None:
    observation = env.reset(seed=0, initial_state_id="init-0")
    percept = ToyVisionPolicy().perceive(np.asarray(observation.arrays["image"]))
    assert percept[0] == 1.0
    np.testing.assert_allclose(percept[3:5], [-0.05, -0.05], atol=0.01)


def test_camera_shift_biases_perception(env: ToyPushEnv) -> None:
    shifted = ToyPushEnv()
    shifted.build(shifted.recipe(PerturbationPoint(values={"camera_dx": 0.04})))
    observation = shifted.reset(seed=0, initial_state_id="init-0")
    shifted.close()
    percept = ToyVisionPolicy().perceive(np.asarray(observation.arrays["image"]))
    assert percept[3] == pytest.approx(-0.09, abs=0.01)


def test_nominal_policy_usually_succeeds() -> None:
    stack = load_stack("mujoco-toy")
    results = [
        rollout(
            stack.env,
            stack.policy,
            EpisodeSpec(episode_id=f"e{s}", seed=s, initial_state_id="init-0", max_steps=150),
            NullObserver(),
            eval_id="test",
        ).success
        for s in range(6)
    ]
    stack.close()
    assert sum(results) >= 5


def test_dim_light_breaks_perception() -> None:
    stack = load_stack("mujoco-toy")
    result = rollout(
        stack.env,
        stack.policy,
        EpisodeSpec(
            episode_id="dark",
            seed=0,
            initial_state_id="init-0",
            max_steps=150,
            perturbation_point=PerturbationPoint(values={"light": 0.08}),
        ),
        NullObserver(),
        eval_id="test",
    )
    stack.close()
    assert not result.success
    assert result.termination_reason == "timeout"
