from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faultline.adapters import Array, EpisodeSpec, InferenceOutput, Observation
from faultline.capture import CaptureSession, describe_adapters
from faultline.ids import content_id
from faultline.promotion import promote_capsule
from faultline.repair import (
    AcceptError,
    RepairPlanError,
    VerificationError,
    accept_fix,
    make_plan,
    verify_repair,
)
from faultline.rollout import rollout
from faultline.schema import (
    GroupKind,
    LifecycleState,
    PerturbationPoint,
    PolicyIdentity,
    RepairLineage,
    RepairPlan,
    VerificationReport,
    VerificationVerdict,
)
from faultline.stacks import Stack
from faultline.stats import holm, mcnemar_exact, paired_change
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.validation import measure_baseline, validate_capsules

from .fakes import FakeEnv, FakePolicy

STEPS = 14
WINDY = PerturbationPoint(values={"wind": 0.5})


@dataclass
class TunedPolicy(FakePolicy):
    """Pushes harder than the original, or weaker."""

    push: float = 0.0
    checkpoint: str = "tuned"

    def identity(self) -> PolicyIdentity:
        return super().identity().model_copy(update={"checkpoint": self.checkpoint})

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        output = super().infer(observation, stochastic_input)
        return InferenceOutput(
            action_chunk=np.asarray(output.action_chunk) + self.push,
            stochastic_input=output.stochastic_input,
            channels=output.channels,
        )


def _stack(policy: FakePolicy | None = None) -> Stack:
    return Stack(name="fake", env=FakeEnv(), policy=policy or FakePolicy(), max_steps=STEPS)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CapsuleStore]:
    with CapsuleStore(tmp_path / "store") as opened:
        yield opened


def _promoted(store: CapsuleStore, point: PerturbationPoint = WINDY) -> LoadedCapsule:
    stack = _stack()
    session = CaptureSession(
        describe_adapters(stack.env, stack.policy), stack.oracles, store=store, stack_name="fake"
    )
    spec = EpisodeSpec("e", seed=3, perturbation_point=point, max_steps=STEPS)
    rollout(stack.env, stack.policy, spec, session, eval_id="t")
    capsule = session.results[-1].capsule
    assert capsule is not None
    baseline = measure_baseline(stack, store, episodes=50)
    ref = store.save_baseline(baseline)
    validate_capsules(stack, store, [capsule], baseline=baseline, baseline_ref=ref)
    promote_capsule(store, capsule.capsule_id, "windy")
    return capsule


def _plan(store: CapsuleStore, **changes: Any) -> RepairPlan:
    settings: dict[str, Any] = {
        "ranges": {"wind": (0.0, 0.6)},
        "held_out": {"strong": PerturbationPoint(values={"wind": 0.9})},
        "episodes": 12,
        **changes,
    }
    return make_plan(_stack(), store, ["windy"], **settings)


def test_statistics() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(1 / 32)
    assert mcnemar_exact(8, 2) == pytest.approx(56 / 1024)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([]) == []
    interval = paired_change(10, 0, 40)
    assert interval.low < -0.25 < interval.high < 0
    even = paired_change(5, 5, 40)
    assert even.low == pytest.approx(-even.high)


def test_a_record_from_an_older_version_loads(store: CapsuleStore) -> None:
    _promoted(store)
    plan = _plan(store, episodes=2, held_out={})
    report, ref = verify_repair(plan, _stack(), _stack(TunedPolicy(push=0.6)), store)
    folder = store.root / "verifications"
    data = json.loads((folder / f"{ref}.json").read_text(encoding="utf-8"))
    for group in data["groups"]:  # as before ADR 0017
        del group["fixed_episodes"], group["broken_episodes"]
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    old = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (folder / f"{old}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    loaded = store.get_verification(old)
    assert loaded.groups[0].fixed == report.groups[0].fixed
    assert loaded.groups[0].fixed_episodes == ()

    data["groups"][0]["repaired_failures"] += 1
    (folder / f"{old}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its content"):
        store.get_verification(old)


def test_a_fix_is_reported_and_accepted(store: CapsuleStore) -> None:
    capsule = _promoted(store)
    plan = _plan(store)
    with pytest.raises(AcceptError, match="promoted"):
        accept_fix(store, "windy")
    report, ref = verify_repair(plan, _stack(), _stack(TunedPolicy(push=0.6)), store)
    assert report.verdict is None
    assert store.get_verification(ref) == report
    kinds = [g.kind for g in report.groups]
    assert kinds == [GroupKind.CAPSULE, GroupKind.REGION, GroupKind.HELD_OUT, GroupKind.CLEAN]
    target = report.groups[0]
    assert target.base_failures >= 10
    assert target.repaired_failures == 0
    assert target.improved
    assert len(target.fixed_episodes) == target.fixed
    assert target.broken_episodes == ()
    assert store.state(capsule.capsule_id) is LifecycleState.REPAIRED
    assert accept_fix(store, "windy", note="good enough") == target
    last = store.history(capsule.capsule_id)[-1]
    assert last.to_state is LifecycleState.VERIFIED
    assert last.evidence["verification"] == ref
    assert last.evidence["note"] == "good enough"


def test_no_change_and_damage_are_reported(store: CapsuleStore) -> None:
    capsule = _promoted(store)
    plan = _plan(store)
    report, _ = verify_repair(plan, _stack(), _stack(TunedPolicy(push=0.0)), store)
    assert all(g.fixed == g.broken == 0 for g in report.groups)
    assert not any(g.improved or g.worse for g in report.groups)
    with pytest.raises(AcceptError, match="no fix to guard"):
        accept_fix(store, "windy")
    # The case can be compared again, here with a checkpoint that forgot the clean task.
    report, _ = verify_repair(plan, _stack(), _stack(TunedPolicy(push=-0.6, checkpoint="b")), store)
    clean = report.groups[-1]
    assert clean.worse
    assert len(clean.broken_episodes) == clean.broken
    assert store.state(capsule.capsule_id) is LifecycleState.REPAIRED


def test_plans_and_reports_from_before_adr_0017_load() -> None:
    folder = Path(__file__).parents[3] / "docs/results/pusht-repair"
    text = (folder / "verification.json").read_text(encoding="utf-8")
    report = VerificationReport.model_validate_json(text)
    assert report.verdict is VerificationVerdict.NOT_SHOWN
    assert content_id(report.plan) == report.plan_id


def test_interrupted_verification_resumes(
    store: CapsuleStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _promoted(store)
    plan = _plan(store, episodes=8)
    calls = 0

    def stop(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 21:
            raise KeyboardInterrupt
        return rollout(*args, **kwargs)

    monkeypatch.setattr("faultline.repair.verify.rollout", stop)
    with pytest.raises(KeyboardInterrupt):
        verify_repair(plan, _stack(), _stack(TunedPolicy(push=0.6)), store)
    report, _ = verify_repair(plan, _stack(), _stack(TunedPolicy(push=0.6)), store, resume=True)
    assert calls == 4 * 8 * 2 + 1
    assert report.groups[0].improved


def test_plans_keep_training_and_tests_apart(store: CapsuleStore) -> None:
    _promoted(store)
    with pytest.raises(RepairPlanError, match="inside the training ranges"):
        _plan(store, held_out={"weak": PerturbationPoint(values={"wind": 0.2})})
    with pytest.raises(RepairPlanError, match="outside the training ranges"):
        _plan(store, ranges={"wind": (0.0, 0.4)})
    with pytest.raises(RepairPlanError, match="unknown perturbation axes"):
        _plan(store, ranges={"wind": (0.0, 0.6), "rain": (0.0, 1.0)})


def test_refusals(store: CapsuleStore) -> None:
    capsule = _promoted(store)
    plan = _plan(store)
    with pytest.raises(VerificationError, match="same"):
        verify_repair(plan, _stack(), _stack(), store)
    lineage = RepairLineage(
        created_at="now",
        plan_id="0" * 64,
        backend="x",
        source_data="d",
        method="m",
        capsules=(capsule.capsule_id,),
        examples=1,
        clean_fraction=0.5,
    )
    with pytest.raises(VerificationError, match="another plan"):
        verify_repair(plan, _stack(), _stack(TunedPolicy(push=0.6)), store, lineage=lineage)
    store.transition(capsule.capsule_id, LifecycleState.RETIRED, actor="t", evidence={})
    with pytest.raises(RepairPlanError, match="retired"):
        _plan(store)
