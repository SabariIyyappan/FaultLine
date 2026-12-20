from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import faultline
from faultline.adapters import EpisodeSpec
from faultline.bench import run_plain_loop
from faultline.cli import app
from faultline.recorder import EpisodeRecorder, Recorder, RecorderError
from faultline.replay import UnsupportedReplayError, action_replay, policy_rerun
from faultline.schema import EnvIdentity, PerturbationPoint, PolicyIdentity, ReproductionLevel
from faultline.stacks import Stack
from faultline.store.capsule import LoadedCapsule

from .fakes import FakeEnv, FakePolicy

POLICY = PolicyIdentity(name="company-policy", checkpoint="s3://weights/42")
ENV = EnvIdentity(benchmark="company-bench", task="pick")
WINDY = PerturbationPoint(values={"wind": 1.0})


def _recorder(root: Path, **kwargs: Any) -> Recorder:
    return Recorder(root, policy=POLICY, env=ENV, **kwargs)


def _record(
    episode: EpisodeRecorder, steps: int = 6, per_chunk: int = 2, offset: float = 0
) -> None:
    for step in range(steps):
        if step % per_chunk == 0:
            episode.inference({"state": np.array([offset + step])}, np.full((4, 1), offset))
        episode.step([offset + step], {"state": np.array([offset + step + 1])})


def _saved(capsule: LoadedCapsule | None) -> LoadedCapsule:
    assert capsule is not None
    return capsule


def test_recorder_is_exported_at_the_top_level() -> None:
    assert faultline.Recorder is Recorder


def test_failure_is_saved_and_success_is_not(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    with recorder.episode(observation={"state": np.zeros(1)}, seed=7) as episode:
        _record(episode)
        capsule = _saved(episode.end(success=False, reason="dropped"))
    with recorder.episode(observation={"state": np.zeros(1)}, seed=8) as episode:
        _record(episode)
        assert episode.end(success=True) is None
    m = capsule.manifest
    assert (m.policy, m.env.task, m.env.env_seed) == (POLICY, "pick", 7)
    assert m.outcome.failure_mode == "dropped"
    assert m.source.runner == "faultline.recorder"
    assert len(capsule.steps()) == 6
    stats = recorder.stats
    assert (stats.started, stats.finished, stats.capsules) == (2, 2, 1)


def test_missing_seed_is_recorded_as_unknown(tmp_path: Path) -> None:
    with _recorder(tmp_path).episode() as episode:
        _record(episode)
        capsule = _saved(episode.end(success=False))
    assert capsule.manifest.episode.seed is None
    assert capsule.manifest.episode.max_steps is None
    assert capsule.manifest.outcome.failure_mode == "failure"


def test_interleaved_episodes_do_not_mix(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    episodes = [recorder.episode(observation={"state": np.zeros(1)}) for _ in range(3)]
    for step in range(5):
        for index, episode in enumerate(episodes):
            if step % (index + 1) == 0:
                episode.inference({"state": np.array([step])}, np.full((4, 1), index))
            episode.step([100 * index + step])
    for index, episode in enumerate(episodes):
        capsule = _saved(episode.end(success=False))
        assert [s.executed_action for s in capsule.steps()] == [
            (100.0 * index + step,) for step in range(5)
        ]
        assert {i.predicted_chunk[0] for i in capsule.inference()} == {(float(index),)}


def test_reused_buffers_are_copied(tmp_path: Path) -> None:
    observation = {"image": np.zeros((2, 2), dtype=np.uint8)}
    action, chunk, noise = np.zeros(1), np.zeros((1, 1)), np.zeros(1)
    with _recorder(tmp_path).episode(observation=observation) as episode:
        for step in range(3):
            for buffer in (observation["image"], action, chunk, noise):
                buffer[...] = step + 1
            episode.inference(observation, chunk, noise=noise)
            episode.step(action, observation)
        capsule = _saved(episode.end(success=False))
    assert [s.executed_action for s in capsule.steps()] == [(1.0,), (2.0,), (3.0,)]
    images = capsule.arrays("observations")
    assert [int(images[f"chunk.{i}.image"].max()) for i in range(3)] == [1, 2, 3]
    assert [float(capsule.arrays("stochastic")[f"chunk.{i}"][0]) for i in range(3)] == [1, 2, 3]


def test_chunks_may_be_executed_partly_and_unevenly(tmp_path: Path) -> None:
    with _recorder(tmp_path).episode() as episode:
        for executed in (3, 1, 2):
            episode.inference({"x": 0.0}, np.zeros((8, 2)))
            for _ in range(executed):
                episode.step([0.0, 0.0])
        capsule = _saved(episode.end(success=False))
    assert [s.key.chunk_index for s in capsule.steps()] == [0, 0, 0, 1, 2, 2]
    assert [i.key.step for i in capsule.inference()] == [0, 3, 4]


def test_settling_steps_before_the_first_inference(tmp_path: Path) -> None:
    with _recorder(tmp_path).episode(observation={"x": 0.0}) as episode:
        for _ in range(10):
            episode.step([0.0])
        episode.inference({"x": 1.0}, np.zeros((4, 1)))
        episode.step([1.0])
        capsule = _saved(episode.end(success=False))
    assert len(capsule.steps()) == 11
    assert capsule.inference()[0].key.step == 10


def test_nested_observations_and_text(tmp_path: Path) -> None:
    observation = {
        "observation/image": np.zeros((2, 2, 3), dtype=np.uint8),
        "agent": {"pos": [1.0, 2.0], "extra": None},
        "prompt": "pick up the cube",
    }
    with _recorder(tmp_path).episode(observation=observation) as episode:
        episode.inference(observation, np.zeros((1, 1)))
        episode.step([0.0], observation)
        arrays = _saved(episode.end(success=False)).arrays("observations")
    assert str(arrays["chunk.0.prompt"]) == "pick up the cube"
    assert arrays["initial.agent.pos"].tolist() == [1.0, 2.0]
    assert "initial.observation.image" in arrays


def test_crash_in_the_loop_saves_nothing_and_passes_through(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    crash = ZeroDivisionError("simulator bug")
    with pytest.raises(ZeroDivisionError) as caught, recorder.episode() as episode:  # noqa: PT012
        _record(episode)
        raise crash
    assert caught.value is crash
    assert recorder.stats.abandoned == 1
    assert recorder.stats.capsules == 0


def test_never_calling_end_saves_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    recorder = _recorder(tmp_path)
    with recorder.episode() as episode:
        _record(episode)
    assert "end(success=...) was never called" in caplog.text
    assert recorder.stats.capsules == 0
    strict = _recorder(tmp_path, strict=True)
    with pytest.raises(RecorderError, match="never called"), strict.episode() as episode:
        _record(episode)


def test_recording_errors_do_not_reach_the_loop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = _recorder(tmp_path)
    with recorder.episode() as episode:
        episode.inference({"x": 0.0}, np.zeros((2, 4, 1)))  # a batch, not one episode
        _record(episode)
        assert episode.end(success=False) is None
    assert "expected (actions, action_dim)" in caplog.text
    assert sum(r.levelno == logging.WARNING for r in caplog.records) == 1
    assert recorder.stats.failed_to_record == 1
    with recorder.episode() as episode:  # the next episode is unaffected
        _record(episode)
        assert episode.end(success=False) is not None


def test_bad_episode_arguments_do_not_reach_the_loop(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    episode = recorder.episode(observation={"x": object()}, seed=1)
    _record(episode)
    assert episode.end(success=False) is None
    assert recorder.stats.failed_to_record == 1


def test_a_store_that_breaks_mid_run_does_not_reach_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(*_: object, **__: object) -> None:
        raise OSError("no space left on device")

    recorder = _recorder(tmp_path)
    monkeypatch.setattr("faultline.recorder.CapsuleStore", full_disk)
    with recorder.episode() as episode:
        _record(episode)
        assert episode.end(success=False) is None
    assert recorder.stats.failed_to_record == 1


def test_strict_mode_raises_recording_errors(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, strict=True)
    with (
        pytest.raises(RecorderError, match="expected \\(actions, action_dim\\)"),
        recorder.episode() as episode,
    ):
        episode.inference({"x": 0.0}, np.zeros((2, 4, 1)))


def test_call_after_end_is_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    episode = _recorder(tmp_path).episode()
    _record(episode)
    episode.end(success=False)
    episode.step([0.0])
    assert "step() was called after the episode ended" in caplog.text


def test_ring_buffer_keeps_only_recent_chunks(tmp_path: Path) -> None:
    with _recorder(tmp_path, ring_chunks=2).episode(observation={"state": 0.0}) as episode:
        _record(episode, steps=10)
        capsule = _saved(episode.end(success=False))
    assert [s.key.step for s in capsule.steps()] == [6, 7, 8, 9]
    assert capsule.manifest.episode.start_step == 6


# ------------------------------------------------------------------------- honesty
def test_identity_only_capsule_can_be_shown_but_not_replayed(tmp_path: Path) -> None:
    with _recorder(tmp_path).episode(seed=1, max_steps=6) as episode:
        _record(episode)
        capsule = _saved(episode.end(success=False))
    caps = capsule.manifest.capabilities
    assert not any({**caps.env.model_dump(), **caps.policy.model_dump()}.values())
    assert capsule.manifest.outcome.failure_mode == "timeout"

    run = CliRunner().invoke
    ref, store = capsule.capsule_id, ["--store", str(tmp_path)]
    assert ref[:12] in run(app, ["list", *store]).output
    assert "company-policy" in run(app, ["show", ref, *store]).output
    for command, reason in (
        (["replay", ref], "no simulator snapshot was recorded"),
        (["rerun", ref], "its starting scene cannot be re-created"),
        (["diff", ref], "its starting scene cannot be re-created"),
    ):
        result = run(app, [*command, *store])
        assert result.exit_code == 2, result.output
        assert reason in result.output
        assert "connect-your-stack" in result.output


class _Loop:
    """A plain loop over the fake stack that can leave evidence out."""

    def __init__(self, root: Path, **kwargs: Any) -> None:
        self.stack = Stack(name="fake", env=FakeEnv(), policy=FakePolicy())
        self.recorder = Recorder.for_stack(self.stack, root, strict=True, **kwargs)

    def run(
        self, *, seed: int | None = 5, snapshot: bool = True, noise: bool = True
    ) -> LoadedCapsule:
        env, policy = self.stack.env, self.stack.policy
        env.build(env.recipe(WINDY))
        observation = env.reset(5)
        rng = np.random.default_rng(0)
        plan: deque[np.ndarray] = deque()
        with self.recorder.episode(
            observation=observation,
            seed=seed,
            max_steps=20,
            perturbation_point=WINDY,
            snapshot=env.snapshot if snapshot else None,
        ) as episode:
            for _ in range(20):
                if not plan:
                    drawn = policy.sample_stochastic_input(rng)
                    output = policy.infer(observation, drawn)
                    episode.inference(
                        observation,
                        output.action_chunk,
                        noise=drawn if noise else None,
                        channels=output.channels,
                    )
                    plan.extend(output.action_chunk[:2])
                action = plan.popleft()
                result = env.step(action)
                observation = result.observation
                episode.step(action, observation, channels=result.channels)
            return _saved(episode.end(success=False))


L = ReproductionLevel


def test_for_stack_with_all_evidence_replays_exactly(tmp_path: Path) -> None:
    for kwargs in ({}, {"ring_chunks": 3}):
        capsule = _Loop(tmp_path, **kwargs).run()
        assert action_replay(FakeEnv(), FakePolicy(), capsule).result.level is (
            L.EXACT_EXECUTION_REPLAY
        )
        assert policy_rerun(FakeEnv(), FakePolicy(), capsule).result.level is (
            L.EXACT_EXECUTION_REPLAY
        )


def test_for_stack_without_noise_never_claims_an_exact_rerun(tmp_path: Path) -> None:
    capsule = _Loop(tmp_path).run(noise=False)
    assert not capsule.manifest.capabilities.policy.stochastic_input_control
    replay = action_replay(FakeEnv(), FakePolicy(), capsule)
    assert replay.result.level is L.TRAJECTORY_REPLAY  # the policy was not reconstructed
    with pytest.raises(UnsupportedReplayError, match="noise was not recorded for 10 of 10"):
        policy_rerun(FakeEnv(), FakePolicy(), capsule)
    fresh = policy_rerun(
        FakeEnv(), FakePolicy(), capsule, captured_noise=False, attempts=10, reference_rate=0.1
    )
    assert fresh.result.level is L.STATISTICAL_REPRODUCTION


def test_for_stack_without_snapshot_or_seed_cannot_be_reproduced(tmp_path: Path) -> None:
    capsule = _Loop(tmp_path).run(snapshot=False, seed=None)
    assert not capsule.manifest.capabilities.env.snapshot_restore
    assert not capsule.manifest.capabilities.env.restageable_initial_condition
    with pytest.raises(UnsupportedReplayError, match="no simulator snapshot"):
        action_replay(FakeEnv(), FakePolicy(), capsule)
    with pytest.raises(UnsupportedReplayError, match="no environment seed"):
        policy_rerun(FakeEnv(), FakePolicy(), capsule)


def test_for_stack_without_snapshot_can_still_rerun_from_the_seed(tmp_path: Path) -> None:
    capsule = _Loop(tmp_path).run(snapshot=False)
    rerun = policy_rerun(FakeEnv(), FakePolicy(), capsule)
    assert rerun.result.level is L.STATISTICAL_REPRODUCTION


def test_for_stack_warns_once_about_undeclared_channels(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stack = Stack(name="fake", env=FakeEnv(), policy=FakePolicy())
    recorder = Recorder.for_stack(stack, tmp_path)
    with recorder.episode() as episode:
        _record(episode)
        capsule = _saved(episode.end(success=False))
    assert caplog.text.count("were not recorded") == 2  # one for each side
    assert capsule.manifest.source.stack == "fake"


def test_plain_loop_matches_with_and_without_recorder(tmp_path: Path) -> None:
    stack = Stack(name="fake", env=FakeEnv(), policy=FakePolicy())
    spec = EpisodeSpec(episode_id="e", seed=1, max_steps=40)
    recorder = Recorder.for_stack(stack, tmp_path, strict=True)
    assert run_plain_loop(stack, spec) == run_plain_loop(stack, spec, recorder)
