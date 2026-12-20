from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faultline.adapters import Array, InferenceOutput, Observation, Snapshot, StepOutput
from faultline.conformance import HINTS, AdapterContractError, check_adapters, report_applies
from faultline.schema import (
    ChannelLayer,
    ChannelSpec,
    CheckStatus,
    ConformanceReport,
    EnvCapabilities,
    PolicyCapabilities,
    PolicyIdentity,
)
from faultline.store.index import CapsuleStore

from .fakes import FakeEnv, FakePolicy


def _status(report: ConformanceReport) -> dict[str, CheckStatus]:
    return {c.name: c.status for c in report.checks}


def _failed(report: ConformanceReport) -> set[str]:
    return {c.name for c in report.checks if c.status is CheckStatus.FAIL}


class LossyRestoreEnv(FakeEnv):
    """Restores position but forgets the step counter that drives observation noise."""

    def restore(self, snapshot: Snapshot) -> Observation:
        self.x = float(snapshot["x"][0])
        return self._obs()


class RepeatableWrongRestoreEnv(FakeEnv):
    """Restores to the same wrong place every time, like an engine whose save function loses an
    offset. Restored runs agree with each other, but not with the run that was never interrupted."""

    def restore(self, snapshot: Snapshot) -> Observation:
        super().restore(snapshot)
        self.x -= 0.3
        return self._obs()


class HiddenStateEnv(FakeEnv):
    """Physics depends on a remembered action that the snapshot leaves out and restore resets."""

    def __init__(self) -> None:
        super().__init__()
        self.previous = 0.0

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        self.previous = 0.0
        return super().reset(seed, initial_state_id)

    def restore(self, snapshot: Snapshot) -> Observation:
        self.previous = 0.0
        return super().restore(snapshot)

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        self.x += 0.01 * self.previous
        self.previous = float(action[0])
        return super().step(action, perturbation_draws)


class NondeterministicEnv(FakeEnv):
    """Physics with hidden, unseeded randomness."""

    def __init__(self, declare: bool = True) -> None:
        super().__init__()
        self.declare = declare
        self.hidden = np.random.default_rng()

    def capabilities(self) -> EnvCapabilities:
        caps = super().capabilities()
        if self.declare:
            return caps
        return caps.model_copy(update={"deterministic_physics": False, "snapshot_restore": False})

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        self.x += float(self.hidden.normal(0, 0.01))
        return super().step(action, perturbation_draws)


class MissingChannelEnv(FakeEnv):
    def channels(self) -> list[ChannelSpec]:
        return [
            *super().channels(),
            ChannelSpec(name="y", order=2, side="env", default_tolerance=0.0),
        ]


class NoiseIgnoringPolicy(FakePolicy):
    """Claims stochastic-input control but samples its own noise."""

    def __init__(self) -> None:
        self.hidden = np.random.default_rng()

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        return super().infer(observation, self.hidden.standard_normal((4, 1)))


class UnstableIdentityPolicy(FakePolicy):
    def __init__(self) -> None:
        self.calls = 0

    def identity(self) -> PolicyIdentity:
        self.calls += 1
        return super().identity().model_copy(update={"config": {"loaded_at": self.calls}})


class LeakyPolicy(FakePolicy):
    """Keeps state across episodes because reset() does not clear it."""

    def __init__(self) -> None:
        self.calls = 0

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        self.calls += 1
        output = super().infer(observation, stochastic_input)
        return InferenceOutput(
            action_chunk=output.action_chunk + 0.01 * self.calls,
            stochastic_input=output.stochastic_input,
            channels=output.channels,
        )


def test_honest_adapters_pass_with_measured_capabilities() -> None:
    report = check_adapters(FakeEnv(), FakePolicy())
    assert report.passed, _failed(report)
    assert report.measured.measured
    assert report.measured.env == FakeEnv().capabilities()
    assert report.measured.policy == FakePolicy().capabilities()


@pytest.mark.parametrize(
    ("env", "policy", "expected", "dropped"),
    [
        (LossyRestoreEnv(), FakePolicy(), {"snapshot_restore"}, "snapshot_restore"),
        (RepeatableWrongRestoreEnv(), FakePolicy(), {"snapshot_restore"}, "snapshot_restore"),
        (HiddenStateEnv(), FakePolicy(), {"snapshot_restore"}, "snapshot_restore"),
        (NondeterministicEnv(), FakePolicy(), {"physics_deterministic"}, "deterministic_physics"),
        (MissingChannelEnv(), FakePolicy(), {"channels_declared"}, None),
        (FakeEnv(), UnstableIdentityPolicy(), {"identity_stable"}, None),
        (FakeEnv(), LeakyPolicy(), {"lifecycle_and_resume"}, None),
    ],
)
def test_broken_adapters_fail_the_right_checks(
    env: FakeEnv, policy: FakePolicy, expected: set[str], dropped: str | None
) -> None:
    report = check_adapters(env, policy)
    assert not report.passed
    failed = _failed(report) - {"capabilities_verified"}
    assert expected <= failed, failed
    if dropped is not None:
        assert getattr(report.declared.env, dropped)
        assert not getattr(report.measured.env, dropped)
        assert _status(report)["capabilities_verified"] is CheckStatus.FAIL


def test_policy_ignoring_supplied_noise_loses_control_and_determinism() -> None:
    report = check_adapters(FakeEnv(), NoiseIgnoringPolicy())
    assert {"inference_deterministic", "stochastic_input_control"} <= _failed(report)
    assert not report.measured.policy.stochastic_input_control
    assert not report.measured.policy.deterministic_inference


def test_honest_nondeterminism_only_warns() -> None:
    report = check_adapters(NondeterministicEnv(declare=False), FakePolicy())
    status = _status(report)
    assert status["physics_deterministic"] is CheckStatus.WARN
    assert status["snapshot_restore"] is CheckStatus.SKIP
    assert report.passed, _failed(report)


def test_honest_nondeterministic_inference_is_not_reported_as_a_state_leak() -> None:
    """For example GPU kernels that do not repeat bit for bit."""

    class Honest(NoiseIgnoringPolicy):
        def capabilities(self) -> PolicyCapabilities:
            return PolicyCapabilities(stochastic_input_control=False, deterministic_inference=False)

    report = check_adapters(FakeEnv(), Honest())
    assert _status(report)["lifecycle_and_resume"] is CheckStatus.PASS
    assert report.passed, _failed(report)


def test_undeclared_model_input_warns() -> None:
    class Opaque(FakePolicy):
        def channels(self) -> list[ChannelSpec]:
            return [
                ChannelSpec(
                    name="obs_x",
                    order=1,
                    side="policy",
                    layer=ChannelLayer.OBSERVATION,
                    default_tolerance=0.0,
                )
            ]

    report = check_adapters(FakeEnv(), Opaque())
    assert _status(report)["model_input_exposed"] is CheckStatus.WARN
    assert report.passed


def test_reports_round_trip_through_the_store(tmp_path: Path) -> None:
    report = check_adapters(FakeEnv(), FakePolicy()).model_copy(update={"stack": "fake"})
    with CapsuleStore(tmp_path) as store:
        ref = store.save_conformance(report)
        assert store.get_conformance(ref[:8]) == report
        latest = store.latest_conformance("fake")
        assert latest is not None
        assert latest[0] == ref
        assert store.latest_conformance("other") is None
    assert report_applies(report, FakeEnv(), FakePolicy())
    assert not report_applies(report, FakeEnv(), UnstableIdentityPolicy())


def test_wrong_return_types_are_named() -> None:
    class RawGymEnv(FakeEnv):
        def step(self, action: Any, perturbation_draws: Any = None) -> Any:
            return np.zeros(1), 0.0, False, False, {}

    with pytest.raises(AdapterContractError, match=r"RawGymEnv\.step\(\) returned tuple"):
        check_adapters(RawGymEnv(), FakePolicy())


def test_missing_methods_are_named() -> None:
    class Half:
        def identity(self) -> None: ...

    with pytest.raises(AdapterContractError, match=r"Half is missing: .*infer"):
        check_adapters(FakeEnv(), Half())  # type: ignore[arg-type]


def test_every_check_has_a_hint() -> None:
    report = check_adapters(FakeEnv(), FakePolicy())
    assert {c.name for c in report.checks} <= set(HINTS)


def test_untouched_objects_are_reported_as_a_warning() -> None:
    class StillObject(FakeEnv):
        def channels(self) -> list[ChannelSpec]:
            cube = super().channels()[0].model_copy(update={"name": "cube", "order": 2})
            return [*super().channels(), cube]

        def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
            output = super().step(action, perturbation_draws)
            return replace(output, channels={**output.channels, "cube": np.zeros(1)})

    report = check_adapters(StillObject(), FakePolicy())
    check = next(c for c in report.checks if c.name == "probe_moves_scene")
    assert check.status is CheckStatus.WARN
    assert "cube never changed" in check.detail
    assert report.passed


def test_unusable_snapshot_names_are_explained() -> None:
    class SlashEnv(FakeEnv):
        def snapshot(self) -> Snapshot:
            return {f"state/{k}": v for k, v in super().snapshot().items()}

        def restore(self, snapshot: Snapshot) -> Observation:
            return super().restore({k.removeprefix("state/"): v for k, v in snapshot.items()})

    report = check_adapters(SlashEnv(), FakePolicy())
    check = next(c for c in report.checks if c.name == "records_valid")
    assert check.status is CheckStatus.FAIL
    assert "use only letters, digits" in check.detail
