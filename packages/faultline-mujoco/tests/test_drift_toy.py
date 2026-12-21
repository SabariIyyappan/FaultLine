from __future__ import annotations

from pathlib import Path

import pytest

from faultline.campaign import episode_specs
from faultline.experiments.drift import (
    Group,
    capture_failures,
    captured_ids,
    plain_diff,
    run_condition,
)
from faultline.experiments.journal import JournalMismatchError
from faultline.rollout import RolloutControl, rollout
from faultline.schema import PolicyIdentity
from faultline.stacks import Stack
from faultline.store.index import CapsuleStore
from faultline.trace import TraceRecorder
from faultline_mujoco.policy import ToyVisionPolicy
from faultline_mujoco.stack import make_stack


class OtherDevicePolicy(ToyVisionPolicy):
    """The same policy on another device: one seed gives another noise stream, as torch does."""

    def identity(self) -> PolicyIdentity:
        identity = super().identity()
        return identity.model_copy(update={"runtime": {**identity.runtime, "device": "other"}})

    def seed_native(self, seed: int) -> None:
        super().seed_native(seed + 1)


def _stack(policy: ToyVisionPolicy) -> Stack:
    base = make_stack()
    return Stack(
        name=base.name,
        env=base.env,
        policy=policy,
        oracles=base.oracles,
        max_steps=base.max_steps,
        initial_state_ids=base.initial_state_ids,
    )


@pytest.fixture
def captured(tmp_path: Path) -> list[str]:
    stack = _stack(ToyVisionPolicy(noise_scale=1.0))
    with CapsuleStore(tmp_path) as store:
        ids = capture_failures(stack, store, failures=3, max_episodes=20)
    stack.close()
    assert len(ids) == 3
    return ids


def test_same_setup_every_arm_with_the_noise_seed_reproduces(
    tmp_path: Path, captured: list[str]
) -> None:
    stack = _stack(ToyVisionPolicy(noise_scale=1.0))
    with CapsuleStore(tmp_path) as store:
        assert captured_ids(store, stack) == captured
        report = run_condition(stack, store, captured, condition="same", attempts=2)
    stack.close()
    assert report.setup_changes == {}
    assert report.e_closed_loop.hits == report.d_closed_loop.hits == 3
    assert report.e_open_loop.hits == report.d_open_loop.hits == 3
    assert report.e_recovered.hits == report.d_recovered.hits == 3
    assert report.a_seed.trials == report.b_seed_and_initial_state.trials == 6
    for capsule in report.capsules:
        assert capsule.d_diff_group is None


def test_on_another_device_only_the_recorded_noise_still_reproduces(
    tmp_path: Path, captured: list[str]
) -> None:
    stack = _stack(OtherDevicePolicy(noise_scale=1.0))
    with CapsuleStore(tmp_path) as store:
        report = run_condition(stack, store, captured, condition="other-device", attempts=1)
    stack.close()
    assert report.setup_changes == {"policy.runtime.device": ["None -> other"]}
    assert report.e_closed_loop.hits == 3
    for capsule in report.capsules:
        if not capsule.d_closed_loop:
            assert capsule.d_diff_group == Group.POLICY.value
            assert capsule.d_diff_what == "executed action"


def test_resuming_with_other_failures_is_refused(tmp_path: Path, captured: list[str]) -> None:
    stack = _stack(ToyVisionPolicy(noise_scale=1.0))
    with CapsuleStore(tmp_path) as store:
        run_condition(stack, store, captured[:1], condition="same", attempts=1)
        with pytest.raises(JournalMismatchError):
            run_condition(stack, store, captured[:2], condition="same", attempts=1, resume=True)
    stack.close()


def test_plain_diff_names_the_first_logged_difference() -> None:
    stack = _stack(ToyVisionPolicy(noise_scale=1.0))
    episode = episode_specs(count=1, base_seed=3, max_steps=40)[0]

    def run(native: int) -> TraceRecorder:
        recorder = TraceRecorder()
        rollout(
            stack.env,
            stack.policy,
            episode,
            recorder,
            eval_id="t",
            control=RolloutControl(native_noise_seed=native),
        )
        return recorder

    first, same, other = run(1).trace, run(1).trace, run(2).trace
    stack.close()
    assert plain_diff(first, same).group is None
    diff = plain_diff(first, other)
    assert diff.group is Group.POLICY
    assert diff.step == 0
