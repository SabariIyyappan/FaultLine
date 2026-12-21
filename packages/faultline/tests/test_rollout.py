from __future__ import annotations

from typing import Any

import numpy as np

from faultline.adapters import EpisodeContext, EpisodeSpec, InferenceOutput, Observation, StepOutput
from faultline.oracles import NearMissOracle, TaskOutcomeOracle
from faultline.rollout import NullObserver, RolloutControl, rollout
from faultline.schema import JoinKey, PerturbationPoint

from .fakes import FakeEnv, FakePolicy


class Recorder(NullObserver):
    def __init__(self) -> None:
        self.events: list[tuple[str, JoinKey]] = []
        self.actions: list[Any] = []
        self.noise: list[Any] = []

    def on_episode_start(self, context: EpisodeContext) -> None:
        self.context = context

    def on_inference(self, key: JoinKey, observation: Observation, output: object) -> None:
        assert isinstance(output, InferenceOutput)
        self.events.append(("inference", key))
        self.noise.append(output.stochastic_input)

    def on_step(self, key: JoinKey, action: Any, output: object) -> None:
        assert isinstance(output, StepOutput)
        self.events.append(("step", key))
        self.actions.append(action)


def _run(spec: EpisodeSpec, control: RolloutControl | None = None) -> tuple[Recorder, bool]:
    recorder = Recorder()
    result = rollout(FakeEnv(), FakePolicy(), spec, recorder, eval_id="e", control=control)
    return recorder, result.success


def test_rollout_reports_chunks_and_steps_in_order() -> None:
    recorder, success = _run(EpisodeSpec(episode_id="ep", seed=1, max_steps=40))
    assert success
    kinds = [kind for kind, _ in recorder.events]
    assert kinds[:4] == ["inference", "step", "step", "inference"]
    seqs = [key.seq for _, key in recorder.events]
    assert seqs == list(range(len(seqs)))
    assert recorder.context.initial_snapshot is not None


def test_rollout_is_deterministic_for_a_seed() -> None:
    a, _ = _run(EpisodeSpec(episode_id="ep", seed=3, max_steps=40))
    b, _ = _run(EpisodeSpec(episode_id="ep", seed=3, max_steps=40))
    np.testing.assert_array_equal(np.stack(a.actions), np.stack(b.actions))


def test_supplied_noise_is_used_verbatim() -> None:
    original, _ = _run(EpisodeSpec(episode_id="ep", seed=3, max_steps=40))
    replay, _ = _run(
        EpisodeSpec(episode_id="ep", seed=999, max_steps=40),
        RolloutControl(stochastic_input=lambda i: original.noise[i]),
    )
    np.testing.assert_array_equal(np.stack(original.actions), np.stack(replay.actions))


def test_action_override_without_policy() -> None:
    actions = [np.array([2.0])] * 6
    recorder, success = _run(
        EpisodeSpec(episode_id="ep", seed=0, max_steps=6),
        RolloutControl(action=lambda s: actions[s], use_policy=False),
    )
    assert success
    assert not any(kind == "inference" for kind, _ in recorder.events)


def test_strong_wind_times_out() -> None:
    _, success = _run(
        EpisodeSpec(
            episode_id="ep",
            seed=0,
            max_steps=20,
            perturbation_point=PerturbationPoint(values={"wind": 1.0}),
        )
    )
    assert not success


def test_oracles() -> None:
    outcome = TaskOutcomeOracle()
    assert outcome.verdict(True, "success") is None
    verdict = outcome.verdict(False, "timeout")
    assert verdict is not None
    assert verdict.failure_mode == "timeout"
    near = NearMissOracle(max_steps=100)
    near.observe(95, None)  # type: ignore[arg-type]
    late = near.verdict(True, "success")
    assert late is not None
    assert not late.is_failure


def test_async_inference_keeps_acting_while_a_chunk_is_late() -> None:
    from faultline.rollout import RolloutControl
    from faultline.trace import TraceRecorder

    def run(delay: int) -> TraceRecorder:
        recorder = TraceRecorder()
        rollout(
            FakeEnv(),
            FakePolicy(),
            EpisodeSpec(episode_id="a", seed=1, max_steps=12),
            recorder,
            eval_id="e",
            control=RolloutControl(arrival_delay=lambda _chunk: delay),
        )
        return recorder

    trace = run(3).trace
    records = trace.inference
    assert [r.arrival_delay_steps for r in records][:2] == [0, 3]
    # The queue holds the 4-action chunk. With one action left (step 3) the next chunk is
    # requested; it arrives 3 steps later, so the robot holds its last action at steps 4 and 5,
    # then skips the 3 actions that are already stale.
    assert records[1].key.step == 6
    assert [s.key.chunk_index for s in trace.steps][:7] == [0, 0, 0, 0, 0, 0, 1]
    assert trace.steps[4].executed_action == trace.steps[3].executed_action
    assert run(3).trace.steps[-1].executed_action == trace.steps[-1].executed_action
