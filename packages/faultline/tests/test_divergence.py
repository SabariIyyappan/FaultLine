from __future__ import annotations

from pathlib import Path

import numpy as np

from faultline.adapters import Array, EpisodeSpec, InferenceOutput, Observation
from faultline.capture import CaptureSession, describe_adapters
from faultline.divergence import DiagnoseMode, diagnose, locate
from faultline.oracles import TaskOutcomeOracle
from faultline.rollout import rollout
from faultline.schema import ChannelLayer, ConfirmationMethod
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.trace import Trace

from .fakes import FakeEnv, FakePolicy


def _capture_success(tmp_path: Path) -> LoadedCapsule:
    env, policy = FakeEnv(), FakePolicy()
    session = CaptureSession(
        describe_adapters(env, policy),
        [TaskOutcomeOracle()],
        store=CapsuleStore(tmp_path),
        persist_all=True,
    )
    rollout(env, policy, EpisodeSpec(episode_id="ok", seed=2, max_steps=40), session, eval_id="e")
    capsule = session.results[0].capsule
    assert capsule is not None
    assert capsule.manifest.outcome.success
    return capsule


class ObservationDriftEnv(FakeEnv):
    """Renders a biased observation, but physics is unchanged."""

    def _obs(self) -> Observation:
        base = super()._obs()
        return Observation(arrays={"x": np.asarray(base.arrays["x"]) + 0.5})


class SluggishPolicy(FakePolicy):
    """Same identity, but its actions are much weaker: a silently changed checkpoint."""

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        output = super().infer(observation, stochastic_input)
        return InferenceOutput(
            action_chunk=output.action_chunk * 0.05,
            stochastic_input=output.stochastic_input,
            channels=output.channels,
        )


def test_faithful_rerun_reports_no_divergence(tmp_path: Path) -> None:
    capsule = _capture_success(tmp_path)
    report = diagnose(FakeEnv(), FakePolicy(), capsule).report
    assert not report.diverged
    assert report.outcome_reproduced
    assert "faithful" in report.summary


def test_harmless_divergence_is_reported_but_not_blamed(tmp_path: Path) -> None:
    capsule = _capture_success(tmp_path)
    report = diagnose(ObservationDriftEnv(), FakePolicy(), capsule).report
    assert report.diverged
    assert report.outcome_reproduced
    assert report.first is not None
    assert report.first.channel == "x"
    assert report.first.layer is ChannelLayer.OBSERVATION
    assert report.confirmed is None
    assert "did not matter" in report.summary


def test_changed_policy_is_confirmed_at_executed_action(tmp_path: Path) -> None:
    capsule = _capture_success(tmp_path)
    report = diagnose(FakeEnv(), SluggishPolicy(), capsule).report
    assert not report.outcome_reproduced
    assert report.confirmed is not None
    assert report.confirmed.layer is ChannelLayer.EXECUTED_ACTION
    assert report.confirmed.step == 0
    assert report.confirmation_method is ConfirmationMethod.SUBSTITUTION


def test_action_replay_mode_blames_environment_state(tmp_path: Path) -> None:
    class HeavierEnv(FakeEnv):
        def step(self, action: Array, perturbation_draws: Array | None = None):  # type: ignore[override]
            return super().step(np.asarray(action) * 0.05, perturbation_draws)

    capsule = _capture_success(tmp_path)
    report = diagnose(HeavierEnv(), FakePolicy(), capsule, mode=DiagnoseMode.ACTION_REPLAY).report
    assert not report.outcome_reproduced
    assert report.confirmed is not None
    assert report.confirmed.channel == "x"
    assert report.confirmed.layer is ChannelLayer.ROBOT_OBJECT_STATE


def test_locate_orders_candidates_causally(tmp_path: Path) -> None:
    capsule = _capture_success(tmp_path)
    original = Trace.from_capsule(capsule)
    assert locate(original, original, capsule.manifest.channels) == []


class NoiseIgnoringPolicy(FakePolicy):
    """Draws its own noise whatever it is given, and reports what it drew."""

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        return super().infer(observation, np.full((4, 1), 0.3))


def test_recorded_noise_is_compared_even_when_no_channel_declares_it(tmp_path: Path) -> None:
    capsule = _capture_success(tmp_path)
    assert all(c.layer is not ChannelLayer.STOCHASTIC_INPUT for c in capsule.manifest.channels)
    report = diagnose(FakeEnv(), NoiseIgnoringPolicy(), capsule).report
    assert report.first is not None
    assert report.first.layer is ChannelLayer.STOCHASTIC_INPUT
    assert report.first.step == 0
