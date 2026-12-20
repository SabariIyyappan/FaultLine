from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, JoinError, describe_adapters, validate_join
from faultline.oracles import TaskOutcomeOracle
from faultline.rollout import rollout
from faultline.schema import InferenceRecord, JoinKey, PerturbationPoint, StepRecord
from faultline.store.index import CapsuleStore

from .fakes import FakeEnv, FakePolicy

WINDY = PerturbationPoint(values={"wind": 1.0})


def _capture(store: CapsuleStore, spec: EpisodeSpec, **kwargs: Any) -> CaptureSession:
    env, policy = FakeEnv(), FakePolicy()
    session = CaptureSession(
        describe_adapters(env, policy), [TaskOutcomeOracle()], store=store, **kwargs
    )
    rollout(env, policy, spec, session, eval_id="eval-1")
    return session


def test_failure_is_persisted_success_is_not(tmp_path: Path) -> None:
    with CapsuleStore(tmp_path) as store:
        ok = _capture(store, EpisodeSpec(episode_id="ok", seed=1, max_steps=40))
        assert ok.results[0].success
        assert ok.results[0].capsule is None

        bad = _capture(
            store, EpisodeSpec(episode_id="bad", seed=1, max_steps=20, perturbation_point=WINDY)
        )
        capsule = bad.results[0].capsule
        assert capsule is not None
        manifest = capsule.manifest
        assert manifest.outcome.success is False
        assert manifest.outcome.failure_mode == "timeout"
        assert manifest.episode.seed == 1
        assert manifest.episode.start_step == 0
        assert manifest.perturbation_point == WINDY
        assert manifest.recipe.params == {"wind": 1.0}
        assert [c.name for c in manifest.channels] == ["x", "obs_x"]
        assert len(capsule.steps()) == 20
        assert len(capsule.inference()) == 10
        assert "initial.x" in capsule.arrays("snapshots")
        stochastic = capsule.arrays("stochastic")
        assert stochastic["chunk.0"].shape == (4, 1)
        assert capsule.inference()[0].stochastic_input_ref == "stochastic/chunk.0"
        assert "chunk.3.x" in capsule.arrays("observations")
        assert len(store.list()) == 1


def test_persist_all_keeps_successes(tmp_path: Path) -> None:
    with CapsuleStore(tmp_path) as store:
        session = _capture(
            store, EpisodeSpec(episode_id="ok", seed=1, max_steps=40), persist_all=True
        )
        capsule = session.results[0].capsule
        assert capsule is not None
        assert capsule.manifest.outcome.success


def test_ring_buffer_keeps_recent_chunks_with_snapshot(tmp_path: Path) -> None:
    with CapsuleStore(tmp_path) as store:
        session = _capture(
            store,
            EpisodeSpec(episode_id="bad", seed=1, max_steps=20, perturbation_point=WINDY),
            ring_chunks=3,
        )
        capsule = session.results[0].capsule
        assert capsule is not None
        steps = capsule.steps()
        assert [s.key.step for s in steps] == list(range(14, 20))
        assert capsule.manifest.episode.start_step == 14
        snapshot = capsule.arrays("snapshots")
        assert int(snapshot["initial.meta"][0]) == 14
        assert len(capsule.inference()) == 3


def test_capture_without_store_reports_verdicts() -> None:
    env, policy = FakeEnv(), FakePolicy()
    session = CaptureSession(describe_adapters(env, policy), [TaskOutcomeOracle()], store=None)
    rollout(
        env,
        policy,
        EpisodeSpec(episode_id="x", seed=0, max_steps=5, perturbation_point=WINDY),
        session,
        eval_id="e",
    )
    assert session.results[0].verdicts
    assert session.results[0].capsule is None


def _key(step: int, chunk: int, seq: int, episode: str = "ep") -> JoinKey:
    return JoinKey(eval_id="e", episode_id=episode, step=step, chunk_index=chunk, seq=seq)


def _step(step: int, chunk: int, seq: int, episode: str = "ep") -> StepRecord:
    return StepRecord(key=_key(step, chunk, seq, episode), executed_action=(0.0,))


def _infer(step: int, chunk: int, seq: int) -> InferenceRecord:
    return InferenceRecord(key=_key(step, chunk, seq), predicted_chunk=((0.0,),))


def test_join_accepts_aligned_streams() -> None:
    validate_join(
        [_step(0, 0, 1), _step(1, 0, 2), _step(2, 1, 4)], [_infer(0, 0, 0), _infer(2, 1, 3)]
    )


@pytest.mark.parametrize(
    ("steps", "inference", "message"),
    [
        ([_step(0, 0, 1), _step(0, 0, 2, "other")], [_infer(0, 0, 0)], "more than one episode"),
        ([_step(0, 0, 1), _step(2, 0, 2)], [_infer(0, 0, 0)], "contiguous"),
        ([_step(0, 0, 1), _step(1, 1, 2)], [_infer(0, 0, 0)], "no inference"),
        ([_step(0, 0, 0)], [_infer(0, 0, 0)], "duplicate"),
        ([_step(0, 0, 0)], [_infer(0, 0, 1)], "precede"),
        ([_step(1, 0, 1)], [_infer(0, 0, 0)], "does not match"),
    ],
)
def test_join_rejects_misaligned_streams(
    steps: list[StepRecord], inference: list[InferenceRecord], message: str
) -> None:
    with pytest.raises(JoinError, match=message):
        validate_join(steps, inference)


def test_large_channels_are_stored_as_arrays() -> None:
    from faultline.arrays import is_inline

    assert is_inline(np.zeros(10))
    assert not is_inline(np.zeros(2048))
    assert not is_inline(np.array(["a"]))
