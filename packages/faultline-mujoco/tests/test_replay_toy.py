from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.replay import action_replay, policy_rerun
from faultline.rollout import RolloutControl, rollout
from faultline.schema import PerturbationPoint, ReproductionLevel
from faultline.stacks import Stack, load_stack
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore

L = ReproductionLevel


@pytest.fixture
def stack() -> Iterator[Stack]:
    loaded = load_stack("mujoco-toy")
    yield loaded
    loaded.close()


def _capture_failures(
    stack: Stack,
    root: Path,
    point: dict[str, float],
    n: int = 12,
    control: RolloutControl | None = None,
) -> list[LoadedCapsule]:
    store = CapsuleStore(root)
    session = CaptureSession(describe_adapters(stack.env, stack.policy), stack.oracles, store=store)
    for seed in range(n):
        spec = EpisodeSpec(
            episode_id=f"ep{seed}",
            seed=seed,
            initial_state_id=stack.initial_state_ids[seed % 4],
            perturbation_point=PerturbationPoint(values=dict(point)),
            max_steps=stack.max_steps,
        )
        rollout(stack.env, stack.policy, spec, session, eval_id="toy", control=control)
    return [r.capsule for r in session.results if r.capsule is not None and not r.success]


def test_toy_failure_replays_exactly(stack: Stack, tmp_path: Path) -> None:
    capsules = _capture_failures(stack, tmp_path, {"camera_dx": 0.03, "obs_noise_std": 20.0})
    assert capsules, "expected camera offset to cause failures"
    capsule = capsules[0]

    replay = action_replay(stack.env, stack.policy, capsule)
    assert replay.result.level is L.EXACT_EXECUTION_REPLAY
    assert replay.comparison.env["image"].max_error == 0.0

    rerun = policy_rerun(stack.env, stack.policy, capsule)
    assert rerun.result.level is L.EXACT_EXECUTION_REPLAY


def test_toy_fresh_noise_reruns_measure_failure_rate(stack: Stack, tmp_path: Path) -> None:
    capsule = _capture_failures(stack, tmp_path, {"light": 0.08}, n=1)[0]
    outcome = policy_rerun(
        stack.env, stack.policy, capsule, attempts=8, captured_noise=False, reference_rate=0.05
    )
    assert all(outcome.reproduced)  # blind policy always times out
    assert outcome.result.level is L.STATISTICAL_REPRODUCTION
    assert np.isclose(outcome.interval.high, 1.0)


def test_replay_pins_when_each_late_chunk_arrived(stack: Stack, tmp_path: Path) -> None:
    late = RolloutControl(arrival_delay=lambda chunk: 1 + chunk % 3)
    capsule = _capture_failures(stack, tmp_path, {"light": 0.08}, n=1, control=late)[0]
    delays = [r.arrival_delay_steps for r in capsule.inference()]
    assert delays[0] == 0
    assert set(delays[1:]) == {1, 2, 3}
    rerun = policy_rerun(stack.env, stack.policy, capsule)
    assert rerun.result.level is L.EXACT_EXECUTION_REPLAY
