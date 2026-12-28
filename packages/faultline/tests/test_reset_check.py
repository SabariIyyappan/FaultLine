from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from faultline.adapters import Array, EpisodeSpec, Observation, StepOutput
from faultline.capture import CaptureSession, describe_adapters
from faultline.conformance import check_adapters
from faultline.divergence import diagnose
from faultline.oracles import TaskOutcomeOracle
from faultline.replay import check_capsule_reset
from faultline.rollout import rollout
from faultline.schema import (
    CheckStatus,
    ConstructionRecipe,
    DivergenceReport,
    EnvCapabilities,
    EnvIdentity,
    ReproductionVerdict,
    ResetStatus,
)
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore

from .fakes import FakeEnv, FakePolicy

CONSISTENT, DIFFERENT, NOT_CHECKED = (
    ResetStatus.CONSISTENT,
    ResetStatus.DIFFERENT,
    ResetStatus.NOT_CHECKED,
)


class LeakyEnv(FakeEnv):
    """Reset is right on a new scene, but keeps a little of the last episode's position."""

    def __init__(self) -> None:
        super().__init__()
        self.new_scene = True

    def close(self) -> None:
        self.new_scene = True

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        left_over = 0.0 if self.new_scene else 0.01 * self.x
        super().reset(seed, initial_state_id)
        self.x = left_over
        return self._obs()

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        self.new_scene = False
        return super().step(action, perturbation_draws)


class ShiftedEnv(FakeEnv):
    """Reset always starts slightly off, on a new scene too."""

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        super().reset(seed, initial_state_id)
        self.x = 0.02
        return self._obs()


class UpgradedEnv(ShiftedEnv):
    def identity(self) -> EnvIdentity:
        return super().identity().model_copy(update={"versions": {"engine": "2"}})


class NoisyEnv(FakeEnv):
    """Physics that never lands in exactly the same place, like GPU physics."""

    def __init__(self) -> None:
        super().__init__()
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        super().reset(seed, initial_state_id)
        self.x = 1e-6 * (1 + self.rng.uniform()) * (-1) ** int(self.rng.integers(2))
        return self._obs()


class NoRebuildEnv(FakeEnv):
    closed = False

    def close(self) -> None:
        self.closed = True

    def build(self, recipe: ConstructionRecipe) -> None:
        if self.closed:
            raise RuntimeError("already closed")
        super().build(recipe)


def _capture(tmp_path: Path, *, ring_chunks: int | None = None) -> LoadedCapsule:
    env, policy = FakeEnv(), FakePolicy()
    with CapsuleStore(tmp_path) as store:
        session = CaptureSession(
            describe_adapters(env, policy),
            [TaskOutcomeOracle()],
            store=store,
            persist_all=True,
            ring_chunks=ring_chunks,
        )
        rollout(env, policy, EpisodeSpec("e", seed=1, max_steps=30), session, eval_id="t")
        capsule = session.results[0].capsule
    assert capsule is not None
    return capsule


@pytest.fixture
def capsule(tmp_path: Path) -> LoadedCapsule:
    return _capture(tmp_path)


def test_sound_reset_is_consistent(capsule: LoadedCapsule) -> None:
    check = check_capsule_reset(FakeEnv(), capsule)
    assert (check.after_use.status, check.saved_start.status) == (CONSISTENT, CONSISTENT)
    assert not check.problem


def test_leftover_state_is_found_although_a_new_scene_starts_right(capsule: LoadedCapsule) -> None:
    check = check_capsule_reset(LeakyEnv(), capsule)
    assert (check.after_use.status, check.saved_start.status) == (DIFFERENT, CONSISTENT)
    assert {d.name for d in check.after_use.differences} == {"x", "observation.x"}
    assert "one episode affects the next" in check.summary


def test_wrong_start_is_found_against_the_saved_state(capsule: LoadedCapsule) -> None:
    check = check_capsule_reset(ShiftedEnv(), capsule)
    assert (check.after_use.status, check.saved_start.status) == (CONSISTENT, DIFFERENT)
    assert check.saved_start.differences[0].error == pytest.approx(0.02)
    assert check.problem
    assert "setup changed" not in check.summary


def test_changed_setup_is_named_as_a_possible_reason(capsule: LoadedCapsule) -> None:
    check = check_capsule_reset(UpgradedEnv(), capsule)
    assert check.setup_changes == ("engine absent -> 2",)
    assert "engine absent -> 2" in check.summary
    assert check.saved_start.status is DIFFERENT
    assert not check.problem


def test_normal_variation_is_not_a_reset_problem() -> None:
    # Measured between new scenes, so physics that never repeats exactly raises no alarm.
    env = NoisyEnv()
    from faultline.replay.reset_check import compare_after_use

    result, _ = compare_after_use(
        env, env.recipe(None), seed=1, initial_state_id=None, actions=[np.ones(1)] * 5
    )
    assert result.status is CONSISTENT


def test_trimmed_recording_still_checks_leftover_state(tmp_path: Path) -> None:
    capsule = _capture(tmp_path, ring_chunks=2)
    assert capsule.manifest.episode.start_step > 0
    check = check_capsule_reset(LeakyEnv(), capsule)
    assert (check.after_use.status, check.saved_start.status) == (DIFFERENT, NOT_CHECKED)
    assert "recording starts at step" in check.summary


def test_environment_without_snapshots_compares_observations(capsule: LoadedCapsule) -> None:
    class NoSnapshots(LeakyEnv):
        def capabilities(self) -> EnvCapabilities:
            return super().capabilities().model_copy(update={"snapshot_restore": False})

    check = check_capsule_reset(NoSnapshots(), capsule)
    assert [d.name for d in check.after_use.differences] == ["observation.x"]
    assert check.saved_start.status is NOT_CHECKED


def test_adapter_error_does_not_lose_the_diagnosis(capsule: LoadedCapsule) -> None:
    report = diagnose(NoRebuildEnv(), FakePolicy(), capsule, check_reset=True).report
    assert report.outcome_reproduced
    assert report.reset is not None
    assert report.reset.after_use.status is NOT_CHECKED
    assert "already closed" in report.reset.summary


def test_diagnosis_reports_a_reset_bug_that_the_rerun_hides(capsule: LoadedCapsule) -> None:
    report = diagnose(LeakyEnv(), FakePolicy(), capsule, check_reset=True).report
    assert report.verdict is ReproductionVerdict.REPRODUCED
    assert not report.candidates
    assert report.reset is not None
    assert report.reset.problem
    assert DivergenceReport.model_validate_json(report.model_dump_json()) == report


def test_reports_from_before_the_check_still_load(capsule: LoadedCapsule) -> None:
    old = json.loads(diagnose(FakeEnv(), FakePolicy(), capsule).report.model_dump_json())
    del old["reset"], old["verdict"]
    assert DivergenceReport.model_validate(old).reset is None


def test_adapter_check_catches_leftover_state() -> None:
    def status(env: FakeEnv) -> CheckStatus:
        report = check_adapters(env, FakePolicy(), isolated_identity=False)
        return next(c.status for c in report.checks if c.name == "reset_after_use")

    assert status(FakeEnv()) is CheckStatus.PASS
    assert status(LeakyEnv()) is CheckStatus.FAIL
