from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faultline.adapters import Array, EpisodeSpec, InferenceOutput, Observation
from faultline.capture import CaptureSession, describe_adapters
from faultline.replay import RerunOutcome, policy_rerun
from faultline.rollout import rollout
from faultline.schema import (
    Baseline,
    LifecycleState,
    PerturbationPoint,
    PolicyCapabilities,
    ReproductionLevel,
    ValidationRule,
    ValidationVerdict,
)
from faultline.stacks import Stack
from faultline.stats import benjamini_hochberg, binomial_tail
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.validation import (
    NotValidatableError,
    decide,
    false_verdict_rates,
    measure_baseline,
    sequential_p_value,
    threshold,
    validate_capsules,
)

from .fakes import FakeEnv, FakePolicy

RULE = ValidationRule()
STEPS = 14


class LuckyPolicy(FakePolicy):
    """Reaches the goal only when its noise is kind: fails many clean episodes by chance."""

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        output = super().infer(observation, stochastic_input)
        noise = np.asarray(output.stochastic_input)
        return InferenceOutput(
            action_chunk=0.75 + 1.5 * noise,
            stochastic_input=noise,
            channels=output.channels,
        )


class PlainPolicy(FakePolicy):
    """Draws no noise, so every rerun is the same."""

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(stochastic_input_control=False, deterministic_inference=True)

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array | None:  # type: ignore[override]
        return None

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        output = super().infer(observation, None)
        return InferenceOutput(action_chunk=output.action_chunk, channels=output.channels)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CapsuleStore]:
    with CapsuleStore(tmp_path / "store") as opened:
        yield opened


def _stack(policy: FakePolicy | None = None) -> Stack:
    return Stack(name="fake", env=FakeEnv(), policy=policy or FakePolicy(), max_steps=STEPS)


def _failures(
    stack: Stack,
    store: CapsuleStore,
    count: int,
    *,
    wind: float = 0.0,
    ring_chunks: int | None = None,
) -> list[LoadedCapsule]:
    session = CaptureSession(
        describe_adapters(stack.env, stack.policy),
        stack.oracles,
        store=store,
        stack_name=stack.name,
        ring_chunks=ring_chunks,
    )
    found: list[LoadedCapsule] = []
    point = PerturbationPoint(values={"wind": wind}) if wind else None
    for seed in range(200):
        spec = EpisodeSpec(f"e{seed}", seed=seed, perturbation_point=point, max_steps=STEPS)
        rollout(stack.env, stack.policy, spec, session, eval_id="t")
        result = session.results[-1]
        if not result.success and result.capsule is not None:
            found.append(result.capsule)
        if len(found) == count:
            return found
    raise AssertionError("not enough failures")


def _baseline(stack: Stack, store: CapsuleStore, episodes: int = 50) -> tuple[Baseline, str]:
    baseline = measure_baseline(stack, store, episodes=episodes)
    return baseline, store.save_baseline(baseline)


# --- the rule ----------------------------------------------------------------------------------
def test_error_rates_stay_below_the_declared_level() -> None:
    # Exact, not simulated: every possible sequence of attempts is accounted for.
    for percent in range(1, 100):
        rate = percent / 100
        validated, rejected = false_verdict_rates(RULE, rate, rate)
        assert validated <= RULE.alpha / 2 + 0.005
        assert rejected <= RULE.alpha / 2 + 0.005


def test_clear_cases_are_decided_and_chance_is_not_confirmed() -> None:
    assert false_verdict_rates(RULE, 0.6, 0.95)[0] > 0.99
    assert false_verdict_rates(RULE, 0.6, 0.47)[0] < 0.001


def test_decide_at_each_look() -> None:
    assert decide(RULE, 0.3, 5, 5) is ValidationVerdict.VALIDATED
    assert decide(RULE, 0.3, 3, 5) is None
    assert decide(RULE, 0.6, 0, 5) is ValidationVerdict.REJECTED
    assert decide(RULE, 0.3, 12, 40) is ValidationVerdict.FLAKY


def test_threshold_accounts_for_a_small_baseline() -> None:
    assert threshold(RULE, 0, 1000) == pytest.approx(0.10)
    assert threshold(RULE, 0, 5) > 0.4
    assert threshold(RULE, 5, 5) == 1.0


def test_p_value_agrees_with_the_decision() -> None:
    validated = [True] * 5
    assert sequential_p_value(RULE, 0.3, validated) <= RULE.alpha
    assert sequential_p_value(RULE, 0.3, [True, False] * 10) > RULE.alpha


def test_statistics_match_known_values() -> None:
    assert binomial_tail(8, 10, 0.5) == pytest.approx(56 / 1024)
    assert binomial_tail(0, 5, 0.0) == 1.0
    # Benjamini and Hochberg (1995), section 3.2: the first four of fifteen are rejected.
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459]
    p += [0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0000]
    assert benjamini_hochberg(p, 0.05) == [True] * 4 + [False] * 11
    assert benjamini_hochberg([], 0.05) == []


def test_looks_must_increase() -> None:
    with pytest.raises(ValueError, match="increasing"):
        ValidationRule(looks=(10, 5))


# --- on a stack ---------------------------------------------------------------------------------
def test_a_real_failure_is_confirmed_with_its_evidence(store: CapsuleStore) -> None:
    stack = _stack()
    capsules = _failures(stack, store, 1, wind=0.9)
    baseline, ref = _baseline(stack, store)
    report = validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)[0]
    assert report.verdict is ValidationVerdict.VALIDATED
    assert report.hits == report.attempts == 5
    capsule_id = capsules[0].capsule_id
    history = store.history(capsule_id)
    assert [t.to_state.value for t in history] == ["candidate", "validated", "confirmed"]
    assert store.get_validation(str(history[-1].evidence["validation"])) == report
    assert history[-1].evidence["reproduction_level"] == "statistical_reproduction"
    assert store.attempts(capsule_id)[0].level is ReproductionLevel.STATISTICAL_REPRODUCTION
    with pytest.raises(NotValidatableError, match="already confirmed"):
        validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)


def test_failures_by_chance_are_not_confirmed(store: CapsuleStore) -> None:
    stack = _stack(LuckyPolicy())
    capsules = _failures(stack, store, 4)
    baseline, ref = _baseline(stack, store, episodes=200)
    assert 0.2 < baseline.failures / baseline.episodes < 0.8
    reports = validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)
    assert ValidationVerdict.VALIDATED not in {r.verdict for r in reports}
    assert all(store.state(c.capsule_id).value in {"rejected", "flaky"} for c in capsules)


def test_validated_alone_can_fail_the_correction_for_many(
    store: CapsuleStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    stack = _stack()
    capsules = _failures(stack, store, 2, wind=0.9)
    baseline, ref = _baseline(stack, store)
    monkeypatch.setattr(
        "faultline.validation.validate.benjamini_hochberg", lambda p, q: [True, False]
    )
    reports = validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)
    assert [r.verdict.value for r in reports] == ["validated", "flaky"]
    assert "not when corrected" in reports[1].summary
    assert store.state(capsules[1].capsule_id) is LifecycleState.FLAKY
    # Alone, the same attempts would pass without the correction.
    with pytest.raises(NotValidatableError, match="already flaky"):
        validate_capsules(stack, store, capsules[1:], baseline=baseline, baseline_ref=ref)


def test_interrupted_run_resumes_to_the_same_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    interrupt_at: int | None = None

    def rerun(*args: Any, **kwargs: Any) -> RerunOutcome:
        nonlocal calls
        calls += 1
        if calls == interrupt_at:
            raise KeyboardInterrupt
        return policy_rerun(*args, **kwargs)

    monkeypatch.setattr("faultline.validation.validate.policy_rerun", rerun)
    stack = _stack(LuckyPolicy())
    with CapsuleStore(tmp_path / "straight") as store:
        capsules = _failures(stack, store, 1)
        baseline, ref = _baseline(stack, store)
        straight = validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)[0]
        assert calls == straight.attempts

    with CapsuleStore(tmp_path / "interrupted") as store:
        capsule = store.import_capsule(capsules[0].path)
        ref = store.save_baseline(baseline)
        calls, interrupt_at = 0, 4
        with pytest.raises(KeyboardInterrupt):
            validate_capsules(stack, store, [capsule], baseline=baseline, baseline_ref=ref)
        assert store.state(capsule.capsule_id) is LifecycleState.CANDIDATE
        resumed = validate_capsules(
            stack, store, [capsule], baseline=baseline, baseline_ref=ref, resume=True
        )[0]
    assert calls == straight.attempts + 1  # nothing ran twice except the interrupted attempt
    assert resumed.model_copy(update={"created_at": straight.created_at}) == straight


def test_stack_that_repeats_exactly_needs_one_rerun(store: CapsuleStore) -> None:
    stack = _stack(PlainPolicy())
    capsules = _failures(stack, store, 1, wind=0.9)
    baseline, ref = _baseline(stack, store, episodes=5)
    report = validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)[0]
    assert report.deterministic
    assert report.attempts == 1
    assert report.p_value is None
    assert store.state(capsules[0].capsule_id) is LifecycleState.CONFIRMED


def test_trimmed_recordings_are_refused(store: CapsuleStore) -> None:
    stack = _stack()
    capsules = _failures(stack, store, 1, wind=0.9, ring_chunks=2)
    baseline, ref = _baseline(stack, store, episodes=5)
    with pytest.raises(NotValidatableError, match="starts at step"):
        validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)


def test_baseline_must_fit_the_capsule(store: CapsuleStore) -> None:
    stack = _stack()
    capsules = _failures(stack, store, 1, wind=0.9)
    baseline = measure_baseline(stack, store, episodes=3, max_steps=STEPS + 1)
    ref = store.save_baseline(baseline)
    with pytest.raises(NotValidatableError, match="steps per episode"):
        validate_capsules(stack, store, capsules, baseline=baseline, baseline_ref=ref)
