"""Failure modes that oracles name, from capture to validation (ADR 0013)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from faultline.adapters import EpisodeSpec, Observation, OracleVerdict, StepOutput
from faultline.capture import CaptureSession, describe_adapters
from faultline.divergence import diagnose
from faultline.oracles import DroppedObjectOracle, TaskOutcomeOracle
from faultline.replay import action_replay, policy_rerun
from faultline.rollout import rollout
from faultline.schema import Baseline, PerturbationPoint
from faultline.stacks import Stack
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.validation import NotValidatableError, measure_baseline, validate_capsules

from .fakes import FakeEnv, FakePolicy

Path3 = list[tuple[float, float, float]]
HELD, OPEN = 0.04, 0.08
STEPS = 14


def _drops(path: Path3) -> list[tuple[int, str]]:
    """Drops found in ``(gripper height, object height, finger opening)`` per step."""
    oracle = DroppedObjectOracle(
        lambda o: {"mug": o.channels["mug"]},
        lambda o: o.channels["gripper"],
        lambda o: float(o.channels["opening"][0]),
    )
    oracle.reset()
    for step, (gripper, mug, opening) in enumerate(path):
        channels = {
            "gripper": np.array([0, 0, gripper]),
            "mug": np.array([0, 0, mug]),
            "opening": np.array([opening]),
        }
        oracle.observe(step, StepOutput(Observation({}), channels, done=False, success=False))
    assert (oracle.verdict(False, "timeout") is not None) == bool(oracle.drops)
    assert oracle.verdict(True, "success") is None
    return oracle.drops


def _carry(start: float, end: float, steps: int = 20) -> Path3:
    return [(h + 0.1, h, HELD) for h in np.linspace(start, end, steps)]


def _leave(height: float, mug: float) -> Path3:
    return [(height + 0.1 + 0.02 * i, mug, OPEN) for i in range(30)]


def _fall(steps: int, opening: float = 0.0) -> Path3:
    return [(0.25, max(0.0, 0.15 - 0.03 * i), opening) for i in range(steps)]


LIFT = _carry(0.0, 0.15)


def test_a_falling_object_is_a_drop() -> None:
    drops = _drops(LIFT + _fall(30))
    assert [name for _, name in drops] == ["mug"]
    assert 20 <= drops[0][0] <= 25


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(LIFT + _carry(0.15, 0.0) + _leave(0.0, 0.0), id="set-down"),
        pytest.param(LIFT + _carry(0.15, 0.08) + _leave(0.08, 0.08), id="set-on-a-shelf"),
        pytest.param(LIFT + _carry(0.15, 0.02) + _leave(0.02, 0.0), id="let-go-just-above"),
        pytest.param(LIFT + _carry(0.15, 0.15), id="still-held"),
        pytest.param(LIFT + _fall(30, OPEN), id="released-into-a-basket"),
        pytest.param([(0.5, 0.0, HELD)] * 40, id="never-touched"),
        pytest.param([(0.5, 0.1 * (i % 2), HELD) for i in range(25)], id="knocked-about"),
    ],
)
def test_other_motion_is_not_a_drop(path: Path3) -> None:
    assert _drops(path) == []


def test_an_object_can_be_dropped_twice() -> None:
    down = [(h + 0.1, 0.0, OPEN) for h in np.linspace(0.15, 0.0, 10)]
    assert len(_drops(LIFT + _fall(10) + down + LIFT + _fall(10))) == 2


class SlowStart:
    """Flags failures in which the point was still behind the start after two steps."""

    name = "slow_start"

    def __init__(self) -> None:
        self.slow = False

    def reset(self) -> None:
        self.slow = False

    def observe(self, step: int, output: StepOutput) -> None:
        if step == 1 and float(output.channels["x"][0]) < LIMIT:
            self.slow = True

    def verdict(self, success: bool, termination_reason: str) -> OracleVerdict | None:
        return None if success or not self.slow else OracleVerdict(self.name, "slow_start")


LIMIT = 0.0


def _stack(*, named: bool = True) -> Stack:
    oracles = [SlowStart(), TaskOutcomeOracle()] if named else [TaskOutcomeOracle()]
    return Stack(
        name="fake", env=FakeEnv(), policy=FakePolicy(), oracles=list(oracles), max_steps=STEPS
    )


def _capture(
    store: CapsuleStore, mode: str, wind: float = 0.9, ring: int | None = None
) -> LoadedCapsule:
    stack = _stack()
    session = CaptureSession(
        describe_adapters(stack.env, stack.policy), stack.oracles, store=store, ring_chunks=ring
    )
    for seed in range(100):
        point = PerturbationPoint(values={"wind": wind})
        spec = EpisodeSpec(f"e{seed}", seed=seed, perturbation_point=point, max_steps=STEPS)
        rollout(stack.env, stack.policy, spec, session, eval_id="t")
        capsule = session.results[-1].capsule
        if capsule is not None and capsule.manifest.outcome.failure_mode == mode:
            return capsule
    raise AssertionError(f"no {mode} failure")


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    with CapsuleStore(tmp_path / "store") as opened:
        yield opened


def test_reruns_are_judged_by_the_oracle_that_flagged_the_failure(store: CapsuleStore) -> None:
    stack = _stack()
    capsule = _capture(store, "slow_start")
    assert capsule.manifest.outcome.oracle == "slow_start"
    replay = action_replay(stack.env, stack.policy, capsule, oracles=stack.oracles)
    assert replay.result.level.value == "exact_execution_replay"
    assert replay.trace.failure_mode == "slow_start"
    report = diagnose(stack.env, stack.policy, capsule, oracles=stack.oracles).report
    assert report.outcome_reproduced

    def hits(stack: Stack) -> tuple[int, int]:
        rerun = policy_rerun(
            stack.env,
            stack.policy,
            capsule,
            attempts=30,
            captured_noise=False,
            oracles=stack.oracles,
        )
        return rerun.result.outcome_reproductions, rerun.result.failure_mode_reproductions

    failed, same_mode = hits(stack)
    assert failed == 30
    assert 0 < same_mode < failed  # the other failures only timed out
    assert hits(_stack(named=False)) == (30, 30)  # without the oracle, only the ending counts


def test_plain_failures_still_compare_how_the_episode_ended(store: CapsuleStore) -> None:
    stack = _stack()
    capsule = _capture(store, "timeout")
    assert capsule.manifest.outcome.oracle == "task_outcome"
    rerun = policy_rerun(
        stack.env, stack.policy, capsule, attempts=20, captured_noise=False, oracles=stack.oracles
    )
    assert rerun.result.failure_mode_reproductions == 20


def test_trimmed_recordings_compare_the_ending(store: CapsuleStore) -> None:
    stack = _stack()
    capsule = _capture(store, "slow_start", ring=2)
    assert capsule.manifest.episode.start_step > 1
    replay = action_replay(stack.env, stack.policy, capsule, oracles=stack.oracles)
    assert replay.result.failure_mode_reproductions == 1


def test_baseline_counts_modes_and_failed_episodes_separately(
    store: CapsuleStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"{__name__}.LIMIT", 9.0)  # every episode starts slowly
    stack = _stack()
    baseline = measure_baseline(stack, store, episodes=12, max_steps=9)
    assert baseline.failed == 12 == baseline.failures
    assert baseline.failure_modes == {"slow_start": 12, "timeout": 12}
    assert baseline.oracles == ("slow_start", "task_outcome")


def test_validation_uses_the_rate_of_the_same_mode(
    store: CapsuleStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"{__name__}.LIMIT", 0.15)
    stack, capsule = _stack(), _capture(store, "slow_start")
    blind = measure_baseline(_stack(named=False), store, episodes=20)
    with pytest.raises(NotValidatableError, match="without the 'slow_start' oracle"):
        validate_capsules(stack, store, [capsule], baseline=blind, baseline_ref="b")
    baseline = measure_baseline(stack, store, episodes=20)
    with pytest.raises(NotValidatableError, match="does not have"):
        validate_capsules(
            _stack(named=False), store, [capsule], baseline=baseline, baseline_ref="b"
        )
    report = validate_capsules(stack, store, [capsule], baseline=baseline, baseline_ref="b")[0]
    assert report.failure_mode == "slow_start"
    assert report.baseline_rate == baseline.failure_modes.get("slow_start", 0) / 20


def test_published_baseline_still_loads() -> None:
    path = Path(__file__).parents[3] / "docs/results/pusht-validation/baseline.json"
    baseline = Baseline.model_validate(json.loads(path.read_text()))
    assert baseline.failures == 26
    assert baseline.oracles == ("task_outcome",)
