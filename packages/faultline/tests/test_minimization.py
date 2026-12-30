from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.minimization import NotMinimizableError, minimize_capsule
from faultline.promotion import PromotionError, promote_capsule
from faultline.rollout import rollout
from faultline.schema import (
    AxisKind,
    Baseline,
    ConstructionRecipe,
    LifecycleState,
    MinimizationReport,
    MinimizationStatus,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
)
from faultline.stacks import Stack
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.validation import measure_baseline, validate_capsules

from .fakes import FakeEnv, FakePolicy

STEPS = 14


class PaintedEnv(FakeEnv):
    """Wind makes the task fail. The paint and the brand of the table do nothing."""

    def perturbation_space(self) -> PerturbationSpace:
        paint = PerturbationAxis(
            name="paint", kind=AxisKind.CONTINUOUS, low=0.0, high=1.0, nominal=0.0
        )
        brand = PerturbationAxis(
            name="brand", kind=AxisKind.CATEGORICAL, choices=("a", "b"), nominal="a"
        )
        axes = (paint, *super().perturbation_space().axes, brand)
        return PerturbationSpace(name="painted", version="1", axes=axes)

    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        values = dict(point.values) if point else {}
        params: dict[str, Any] = {"wind": 0.0, "paint": 0.0, "brand": "a", **values}
        return ConstructionRecipe(builder="fake", builder_version="1", params=params)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CapsuleStore]:
    with CapsuleStore(tmp_path / "store") as opened:
        yield opened


def _stack() -> Stack:
    return Stack(name="fake", env=PaintedEnv(), policy=FakePolicy(), max_steps=STEPS)


def _confirmed(
    stack: Stack, store: CapsuleStore, **values: float | str
) -> tuple[LoadedCapsule, Baseline, str]:
    session = CaptureSession(
        describe_adapters(stack.env, stack.policy),
        stack.oracles,
        store=store,
        stack_name=stack.name,
    )
    point = PerturbationPoint(values=values)
    spec = EpisodeSpec("e", seed=3, perturbation_point=point, max_steps=STEPS)
    rollout(stack.env, stack.policy, spec, session, eval_id="t")
    capsule = session.results[-1].capsule
    assert capsule is not None
    assert not session.results[-1].success
    baseline = measure_baseline(stack, store, episodes=50)
    ref = store.save_baseline(baseline)
    validate_capsules(stack, store, [capsule], baseline=baseline, baseline_ref=ref)
    assert store.state(capsule.capsule_id) is LifecycleState.CONFIRMED
    return capsule, baseline, ref


def test_only_the_cause_is_left(store: CapsuleStore) -> None:
    stack = _stack()
    capsule, baseline, ref = _confirmed(stack, store, wind=1.0, paint=0.7, brand="b")
    # Reruns draw new noise on every run of this test. One halving ends at wind 0.5, which fails 95% of
    # the time. More can end near 0.375, which fails 74% and is not always confirmed.
    report, report_id = minimize_capsule(
        stack, store, capsule, baseline=baseline, baseline_ref=ref, halvings=1
    )
    assert report.status is MinimizationStatus.MINIMIZED
    assert report.minimized.values["paint"] == 0.0
    assert report.minimized.values["brand"] == "a"
    wind = report.minimized.values["wind"]
    assert isinstance(wind, float)
    assert 0.1 < wind < 1.0
    assert store.get_minimization(report_id) == report
    assert store.state(capsule.capsule_id) is LifecycleState.MINIMIZED

    assert report.child_id is not None
    child = store.get(report.child_id)
    assert child.manifest.parent_id == capsule.capsule_id
    assert child.manifest.perturbation_point == report.minimized
    assert child.manifest.episode.seed == capsule.manifest.episode.seed
    assert store.state(report.child_id) is LifecycleState.CONFIRMED
    assert store.children(capsule.capsule_id) == [report.child_id]

    with pytest.raises(PromotionError, match=r"promote .* instead"):
        promote_capsule(store, capsule.capsule_id, "headwind")
    promote_capsule(store, report.child_id, "headwind")
    assert store.state("headwind") is LifecycleState.PROMOTED
    assert store.aliases(report.child_id) == ["headwind"]


def test_interrupted_search_gives_the_same_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stack = _stack()
    with CapsuleStore(tmp_path / "whole") as store:
        capsule, baseline, ref = _confirmed(stack, store, wind=1.0, paint=0.7)
    shutil.copytree(tmp_path / "whole", tmp_path / "interrupted")

    def search(store: CapsuleStore, *, resume: bool) -> MinimizationReport:
        return minimize_capsule(
            stack, store, capsule, baseline=baseline, baseline_ref=ref, resume=resume
        )[0]

    with CapsuleStore(tmp_path / "whole") as store:
        whole = search(store, resume=False)

    calls = 0

    def stop(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls > 8:
            raise KeyboardInterrupt
        return rollout(*args, **kwargs)

    with CapsuleStore(tmp_path / "interrupted") as store:
        with monkeypatch.context() as patch:
            patch.setattr("faultline.minimization.rollout", stop)
            with pytest.raises(KeyboardInterrupt):
                search(store, resume=False)
        resumed = search(store, resume=True)
    assert resumed.steps == whole.steps
    assert resumed.minimized == whole.minimized
    assert resumed.rollouts == whole.rollouts > 8


def test_budget_ends_the_search(store: CapsuleStore) -> None:
    stack = _stack()
    capsule, baseline, ref = _confirmed(stack, store, wind=1.0, paint=0.7)
    report, _ = minimize_capsule(
        stack, store, capsule, baseline=baseline, baseline_ref=ref, budget=44
    )
    assert report.budget_exhausted
    assert report.rollouts <= 44
    assert report.minimized.values == {"paint": 0.0, "wind": 1.0, "brand": "a"}
    assert "ended the search early" in report.summary


def test_already_minimal_makes_no_child(store: CapsuleStore) -> None:
    stack = _stack()
    capsule, baseline, ref = _confirmed(stack, store, wind=0.5)
    report, _ = minimize_capsule(
        stack, store, capsule, baseline=baseline, baseline_ref=ref, halvings=0
    )
    assert report.status is MinimizationStatus.ALREADY_MINIMAL
    assert report.child_id is None
    assert store.state(capsule.capsule_id) is LifecycleState.CONFIRMED
    promote_capsule(store, capsule.capsule_id, "breeze")


def test_unconfirmed_result_leaves_the_capsule_alone(
    store: CapsuleStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    stack = _stack()
    capsule, baseline, ref = _confirmed(stack, store, wind=1.0, paint=0.7)
    monkeypatch.setattr("faultline.validation.validate.benjamini_hochberg", lambda p, q: [False])
    report, _ = minimize_capsule(stack, store, capsule, baseline=baseline, baseline_ref=ref)
    assert report.status is MinimizationStatus.NOT_CONFIRMED
    assert store.state(capsule.capsule_id) is LifecycleState.CONFIRMED


def test_refusals(store: CapsuleStore) -> None:
    stack = _stack()
    capsule, baseline, ref = _confirmed(stack, store, wind=1.0)
    promote_capsule(store, capsule.capsule_id, "gust")
    with pytest.raises(NotMinimizableError, match="promoted, not confirmed"):
        minimize_capsule(stack, store, capsule, baseline=baseline, baseline_ref=ref)
    with pytest.raises(PromotionError, match="not confirmed"):
        promote_capsule(store, capsule.capsule_id, "gust")
    other, _, _ = _confirmed(stack, store, wind=0.9)
    with pytest.raises(PromotionError, match="already belongs"):
        promote_capsule(store, other.capsule_id, "gust")
