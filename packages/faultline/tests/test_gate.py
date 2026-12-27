from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.gate import (
    GateError,
    case_rates,
    decide_case,
    decide_clean,
    overall,
    render_markdown,
    run_gate,
)
from faultline.promotion import promote_capsule
from faultline.repair import accept_fix, make_plan, verify_repair
from faultline.rollout import rollout
from faultline.schema import EnvIdentity, GateRule, GateVerdict, LifecycleState, PerturbationPoint
from faultline.stacks import Stack
from faultline.store.index import CapsuleStore
from faultline.validation import measure_baseline, validate_capsules

from .fakes import FakeEnv, FakePolicy
from .test_repair import STEPS, TunedPolicy

RULE = GateRule(clean_episodes=12)
PASSED, BLOCKED, CANNOT_TELL = GateVerdict.PASSED, GateVerdict.BLOCKED, GateVerdict.CANNOT_TELL


def _stack(push: float | None = None, checkpoint: str = "tuned", name: str = "fake") -> Stack:
    policy = FakePolicy() if push is None else TunedPolicy(push=push, checkpoint=checkpoint)
    return Stack(name=name, env=FakeEnv(), policy=policy, max_steps=STEPS)


def _promote(store: CapsuleStore, seed: int, name: str) -> str:
    stack = _stack()
    session = CaptureSession(
        describe_adapters(stack.env, stack.policy), stack.oracles, store=store, stack_name="fake"
    )
    point = PerturbationPoint(values={"wind": 0.5})
    spec = EpisodeSpec(name, seed=seed, perturbation_point=point, max_steps=STEPS)
    rollout(stack.env, stack.policy, spec, session, eval_id="t")
    capsule = session.results[-1].capsule
    assert capsule is not None
    baseline = measure_baseline(stack, store, episodes=50)
    ref = store.save_baseline(baseline)
    validate_capsules(stack, store, [capsule], baseline=baseline, baseline_ref=ref)
    promote_capsule(store, capsule.capsule_id, name)
    return capsule.capsule_id


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CapsuleStore]:
    with CapsuleStore(tmp_path / "store") as opened:
        yield opened


@pytest.fixture
def fixed(store: CapsuleStore) -> str:
    """A capsule whose repair was accepted."""
    capsule_id = _promote(store, 3, "windy")
    plan = make_plan(_stack(), store, ["windy"], ranges={"wind": (0.0, 0.6)}, episodes=12)
    verify_repair(plan, _stack(), _stack(0.6), store)
    accept_fix(store, "windy")
    assert store.state(capsule_id) is LifecycleState.VERIFIED
    return capsule_id


def test_rule_blocks_a_good_checkpoint_rarely() -> None:
    rule = GateRule()
    for cases in (1, 5):
        for bar in (0.5, 0.72, 0.95):
            blocked, _ = case_rates(rule, bar, bar, cases=cases)
            _, passed = case_rates(rule, bar, bar, cases=cases)
            assert blocked <= rule.alpha / (cases + 1)
            assert passed <= rule.alpha
    # The numbers quoted in ADR 0016, for a failure that went from 92% to 52%.
    blocked, passed = case_rates(rule, (0.925 + 0.52) / 2, 0.52, cases=1)
    assert blocked < 0.001
    assert passed == pytest.approx(0.63, abs=0.01)


def test_decisions() -> None:
    rule = GateRule()
    assert decide_case(rule, 0.5, 5, 5, cases=1) is None
    assert decide_case(rule, 0.5, 10, 10, cases=1) is BLOCKED
    assert decide_case(rule, 0.5, 0, 10, cases=1) is PASSED
    assert decide_case(rule, 0.5, 20, 40, cases=1) is CANNOT_TELL
    assert decide_clean(rule, 0, 40, 40, cases=1) is None  # no limit: only reported
    strict = GateRule(clean_limit=0.10)
    assert decide_clean(strict, 0, 6, 40, cases=1) is BLOCKED
    assert decide_clean(strict, 0, 4, 40, cases=1) is CANNOT_TELL
    assert decide_clean(strict, 9, 9, 40, cases=1) is CANNOT_TELL
    assert decide_clean(strict, 0, 0, 40, cases=1) is PASSED
    assert decide_clean(strict, 90, 90, 400, cases=1) is PASSED
    assert overall([PASSED, CANNOT_TELL, BLOCKED]) is BLOCKED
    assert overall([PASSED, CANNOT_TELL]) is CANNOT_TELL
    assert overall([PASSED, PASSED]) is PASSED
    assert overall([]) is CANNOT_TELL


def test_good_passes_and_bad_is_blocked_again_and_again(store: CapsuleStore, fixed: str) -> None:
    good, ref = run_gate(_stack(0.7, "good"), _stack(), store, rule=RULE)
    assert good.verdict is PASSED
    assert good.cases[0].name == "windy"
    assert "✅ Passed" in render_markdown(good)
    assert store.get_gate(ref) == good
    for _ in range(2):
        bad, _ = run_gate(_stack(0.0, "bad"), _stack(), store, rule=RULE)
        assert bad.verdict is BLOCKED
        assert bad.cases[0].verdict is BLOCKED
        assert store.state(fixed) is LifecycleState.VERIFIED


def test_clean_loss_is_reported_and_blocks_only_with_a_limit(
    store: CapsuleStore, fixed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def only_clean_fails(stack: Stack, spec: EpisodeSpec, noise_seed: int) -> bool:
        return stack.policy.identity().checkpoint == "bad" and "clean" in spec.episode_id

    monkeypatch.setattr("faultline.gate.run._failed", only_clean_fails)
    report, _ = run_gate(_stack(0.6, "bad"), _stack(), store, rule=RULE)
    assert report.clean.verdict is None
    assert report.clean.candidate_failures == RULE.clean_episodes
    assert report.verdict is PASSED
    assert "Reported" in render_markdown(report)
    limited = RULE.model_copy(update={"clean_limit": 0.1})
    report, _ = run_gate(_stack(0.6, "bad"), _stack(), store, rule=limited)
    assert report.cases[0].verdict is PASSED
    assert report.clean.verdict is BLOCKED
    assert report.verdict is BLOCKED


def test_nothing_tested_is_never_a_pass(store: CapsuleStore) -> None:
    _promote(store, 3, "windy")
    report, _ = run_gate(_stack(0.6), _stack(), store, rule=RULE)
    assert report.clean.verdict is None
    assert report.verdict is CANNOT_TELL
    assert [(o.name, o.state) for o in report.not_run] == [("windy", LifecycleState.PROMOTED)]


def test_a_case_that_cannot_run(
    store: CapsuleStore, fixed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(stack: Stack, spec: EpisodeSpec, noise_seed: int) -> bool:
        if "clean" not in spec.episode_id:
            raise RuntimeError("no renderer")
        return False

    with monkeypatch.context() as patch:
        patch.setattr("faultline.gate.run._failed", crash)
        report, _ = run_gate(_stack(0.6), _stack(), store, rule=RULE)
    assert report.verdict is CANNOT_TELL
    assert "no renderer" in report.cases[0].reason
    odd = report.cases[0].model_copy(update={"reason": "a|b\n<c>"})
    text = render_markdown(report.model_copy(update={"cases": (odd,)}))
    assert "⚠️ Cannot tell" in text
    assert "a\\|b &lt;c>" in text

    changed = EnvIdentity(benchmark="fake", task="reach", task_version="2")
    monkeypatch.setattr(FakeEnv, "identity", lambda self: changed)
    report, _ = run_gate(_stack(0.6), _stack(), store, rule=RULE)
    assert report.verdict is CANNOT_TELL
    assert "task version" in report.cases[0].reason


def test_new_library_versions_are_noted(
    store: CapsuleStore, fixed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    upgraded = EnvIdentity(benchmark="fake", task="reach", versions={"sim": "2"})
    monkeypatch.setattr(FakeEnv, "identity", lambda self: upgraded)
    report, _ = run_gate(_stack(0.6), _stack(), store, rule=RULE)
    assert report.verdict is PASSED
    assert report.cases[0].notes == ("sim: none -> 2",)


def test_missing_evidence_and_other_stacks(store: CapsuleStore, fixed: str) -> None:
    for path in (store.root / "verifications").glob("*.json"):
        path.unlink()
    report, _ = run_gate(_stack(0.6), _stack(), store, rule=RULE)
    assert report.verdict is CANNOT_TELL
    assert "no usable evidence" in report.cases[0].reason
    other, _ = run_gate(_stack(0.6, name="b"), _stack(name="b"), store, rule=RULE)
    assert not other.cases
    assert "'fake'" in other.not_run[0].reason
    with pytest.raises(GateError, match="different environments"):
        run_gate(_stack(0.6), _stack(name="b"), store, rule=RULE)


def test_interrupted_gate_resumes(
    store: CapsuleStore, fixed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def stop(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 8:
            raise KeyboardInterrupt
        return rollout(*args, **kwargs)

    monkeypatch.setattr("faultline.gate.run.rollout", stop)
    with pytest.raises(KeyboardInterrupt):
        run_gate(_stack(0.6), _stack(), store, rule=RULE)
    report, _ = run_gate(_stack(0.6), _stack(), store, rule=RULE, resume=True)
    assert report.verdict is PASSED
    assert calls == 1 + report.cases[0].attempts + 2 * RULE.clean_episodes


def test_pinned_reference_runs_once(
    store: CapsuleStore, fixed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []

    def count(stack: Stack, spec: EpisodeSpec, noise_seed: int) -> bool:
        ran.append(stack.policy.identity().checkpoint)
        return False

    monkeypatch.setattr("faultline.gate.run._failed", count)
    pinned = _stack(0.5, "ref").policy.identity().model_copy(update={"content_hash": "0" * 64})
    for expected in (12, 0):
        ran.clear()
        reference = _stack(0.5, "ref")
        monkeypatch.setattr(reference.policy, "identity", lambda: pinned)
        run_gate(_stack(0.6, "new"), reference, store, rule=RULE)
        assert ran.count("ref") == expected
