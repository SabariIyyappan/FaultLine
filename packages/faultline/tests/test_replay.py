from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.oracles import TaskOutcomeOracle
from faultline.replay import UnsupportedReplayError, action_replay, policy_rerun
from faultline.rollout import rollout
from faultline.schema import AttemptKind, PerturbationPoint, ReproductionLevel
from faultline.stats import wilson_interval
from faultline.store.capsule import CapsuleDraft, LoadedCapsule, write_capsule
from faultline.store.index import CapsuleStore

from .fakes import FakeEnv, FakePolicy

L = ReproductionLevel


def _failure(tmp_path: Path, **kwargs: Any) -> LoadedCapsule:
    env, policy = FakeEnv(), FakePolicy()
    store = CapsuleStore(tmp_path)
    session = CaptureSession(
        describe_adapters(env, policy), [TaskOutcomeOracle()], store=store, **kwargs
    )
    spec = EpisodeSpec(
        episode_id="bad",
        seed=5,
        max_steps=20,
        perturbation_point=PerturbationPoint(values={"wind": 1.0}),
    )
    rollout(env, policy, spec, session, eval_id="eval")
    capsule = session.results[0].capsule
    assert capsule is not None
    return capsule


def test_action_replay_is_exact(tmp_path: Path) -> None:
    capsule = _failure(tmp_path)
    outcome = action_replay(FakeEnv(), FakePolicy(), capsule)
    assert outcome.result.kind is AttemptKind.ACTION_REPLAY
    assert outcome.result.level is L.EXACT_EXECUTION_REPLAY
    assert outcome.comparison.env["x"].max_error == 0.0
    assert not outcome.comparison.policy


def test_action_replay_from_ring_buffer_start(tmp_path: Path) -> None:
    capsule = _failure(tmp_path, ring_chunks=2)
    assert capsule.manifest.episode.start_step > 0
    outcome = action_replay(FakeEnv(), FakePolicy(), capsule)
    assert outcome.result.level is L.EXACT_EXECUTION_REPLAY
    assert len(outcome.trace.steps) == len(capsule.steps())


def test_rerun_with_captured_noise_is_exact(tmp_path: Path) -> None:
    capsule = _failure(tmp_path)
    outcome = policy_rerun(FakeEnv(), FakePolicy(), capsule)
    assert outcome.result.level is L.EXACT_EXECUTION_REPLAY
    assert outcome.result.used_captured_stochastic_input is True
    assert all(c.within_tolerance for c in outcome.comparisons[0].policy.values())


def test_rerun_with_captured_noise_from_ring_buffer_start_is_exact(tmp_path: Path) -> None:
    capsule = _failure(tmp_path, ring_chunks=2)
    outcome = policy_rerun(FakeEnv(), FakePolicy(), capsule)
    assert outcome.result.level is L.EXACT_EXECUTION_REPLAY


def test_fresh_noise_rerun_claims_statistical_only_above_reference(tmp_path: Path) -> None:
    capsule = _failure(tmp_path)
    above = policy_rerun(
        FakeEnv(), FakePolicy(), capsule, attempts=10, captured_noise=False, reference_rate=0.1
    )
    assert all(above.reproduced)
    assert above.result.level is L.STATISTICAL_REPRODUCTION
    unknown = policy_rerun(FakeEnv(), FakePolicy(), capsule, attempts=10, captured_noise=False)
    assert unknown.result.level is L.NOT_REPRODUCED


def test_seed_only_rejects_captured_noise(tmp_path: Path) -> None:
    capsule = _failure(tmp_path)
    with pytest.raises(ValueError, match="seed-only"):
        policy_rerun(FakeEnv(), FakePolicy(), capsule, seed_only=True)
    outcome = policy_rerun(
        FakeEnv(), FakePolicy(), capsule, seed_only=True, captured_noise=False, attempts=3
    )
    assert outcome.result.kind is AttemptKind.SEED_ONLY


def test_seed_only_needs_full_episode(tmp_path: Path) -> None:
    capsule = _failure(tmp_path, ring_chunks=2)
    with pytest.raises(UnsupportedReplayError):
        policy_rerun(FakeEnv(), FakePolicy(), capsule, seed_only=True, captured_noise=False)


def _without(capsule: LoadedCapsule, root: Path, **episode: Any) -> LoadedCapsule:
    """The same evidence as ``capsule``, with some episode facts not recorded."""
    m = capsule.manifest
    manifest = m.model_copy(
        update={"episode": m.episode.model_copy(update=episode), "artifacts": ()}
    )
    arrays = {group: capsule.arrays(group) for group in capsule.array_groups()}
    return write_capsule(
        root,
        CapsuleDraft(
            manifest=manifest, steps=capsule.steps(), inference=capsule.inference(), arrays=arrays
        ),
    )


def test_missing_seed_only_matters_without_the_snapshot(tmp_path: Path) -> None:
    capsule = _without(_failure(tmp_path / "a"), tmp_path / "b", seed=None)
    assert action_replay(FakeEnv(), FakePolicy(), capsule).result.level is (
        L.EXACT_EXECUTION_REPLAY
    )
    assert policy_rerun(FakeEnv(), FakePolicy(), capsule).result.level is L.EXACT_EXECUTION_REPLAY
    with pytest.raises(UnsupportedReplayError, match="no environment seed was recorded"):
        policy_rerun(FakeEnv(), FakePolicy(), capsule, seed_only=True, captured_noise=False)


def test_missing_step_budget_blocks_reruns_but_not_action_replay(tmp_path: Path) -> None:
    capsule = _without(_failure(tmp_path / "a"), tmp_path / "b", max_steps=None)
    assert action_replay(FakeEnv(), FakePolicy(), capsule).result.level is (
        L.EXACT_EXECUTION_REPLAY
    )
    with pytest.raises(UnsupportedReplayError, match="no step budget was recorded"):
        policy_rerun(FakeEnv(), FakePolicy(), capsule)


def test_wilson_interval() -> None:
    interval = wilson_interval(9, 10)
    assert 0.59 < interval.low < 0.6
    assert interval.high > 0.98
    assert wilson_interval(0, 0).low == 0.0
    with pytest.raises(ValueError, match="between"):
        wilson_interval(3, 2)
