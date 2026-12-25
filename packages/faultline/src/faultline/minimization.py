"""Reduce a confirmed failure to the smallest perturbation that still causes it (ADR 0014)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pydantic import JsonValue

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.experiments.journal import Journal
from faultline.ids import content_id, short_id
from faultline.replay.evidence import capsule_oracle
from faultline.rollout import RolloutControl, rollout
from faultline.schema import (
    AxisKind,
    Baseline,
    LifecycleState,
    MinimizationReport,
    MinimizationStatus,
    MinimizationStep,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
    PerturbationValue,
    ValidationRule,
    ValidationVerdict,
)
from faultline.stacks import Stack
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.trace import Trace, TraceRecorder
from faultline.validation import (
    baseline_mismatch,
    decide,
    repeats_exactly,
    threshold,
    validate_capsules,
)

ACTOR = "faultline minimize"
Values = dict[str, PerturbationValue]


class NotMinimizableError(RuntimeError):
    """The capsule, its state, or the stack does not allow a minimization."""


class _BudgetExhaustedError(Exception):
    pass


def _silent(message: str) -> None:
    del message


def require_minimizable(store: CapsuleStore, capsule: LoadedCapsule) -> None:
    """Raise unless the capsule can be minimized. Needs no stack."""
    m = capsule.manifest
    state = store.state(capsule.capsule_id)
    problem = None
    if state is not LifecycleState.CONFIRMED:
        problem = f"it is {state.value}, not confirmed; run `faultline validate` first"
    elif m.perturbation_space is None or m.perturbation_point is None:
        problem = "it was recorded without a perturbation, so there is nothing to reduce"
    elif not _changed(m.perturbation_space, dict(m.perturbation_point.values)):
        problem = "its perturbation is nominal, so there is nothing to reduce"
    elif m.episode.seed is None or m.episode.max_steps is None:
        problem = "its seed or step budget was not recorded, so its start cannot be repeated"
    if problem:
        raise NotMinimizableError(f"cannot minimize {short_id(capsule.capsule_id)}: {problem}")


def _changed(space: PerturbationSpace, values: Values) -> list[PerturbationAxis]:
    """Axes that are away from nominal."""
    return [a for a in space.axes if values.get(a.name, a.nominal) != a.nominal]


def _halfway(axis: PerturbationAxis, good: float, bad: float) -> PerturbationValue | None:
    """A value between ``good`` and ``bad``, or None if there is none left to try."""
    middle: float = (good + bad) / 2
    if axis.kind is AxisKind.DISCRETE:
        middle = round(middle)
    return None if middle in (good, bad) else middle


@dataclass
class _Search:
    stack: Stack
    capsule: LoadedCapsule
    rule: ValidationRule
    limit: float
    mode: str
    budget: int
    journal: Journal
    progress: Callable[[str], None]
    deterministic: bool
    used: int = 0
    exhausted: bool = False
    steps: list[MinimizationStep] = field(default_factory=list[MinimizationStep])
    tried: dict[str, bool] = field(default_factory=dict[str, bool])

    @property
    def noise_seed(self) -> int:
        """Apart from the seeds that validation derives from the same ID."""
        return int(self.capsule.capsule_id[12:24], 16)

    def spec(self, values: Values, label: str) -> EpisodeSpec:
        m = self.capsule.manifest
        assert m.episode.seed is not None
        assert m.episode.max_steps is not None
        return EpisodeSpec(
            episode_id=f"{m.source.episode_id}/{label}",
            seed=m.episode.seed,
            initial_state_id=m.episode.initial_state_id,
            perturbation_point=PerturbationPoint(values=values),
            max_steps=m.episode.max_steps,
        )

    def _fails(self, values: Values) -> bool:
        """One rerun of the condition: does the same failure happen?"""
        key = f"rerun/{self.used}"
        if key not in self.journal:
            judge = capsule_oracle(self.capsule, self.stack.oracles)
            recorder = TraceRecorder([judge] if judge else [])
            rollout(
                self.stack.env,
                self.stack.policy,
                self.spec(values, f"minimize-{self.used}"),
                recorder,
                eval_id=self.capsule.manifest.source.eval_id,
                control=RolloutControl(policy_noise_seed=self.noise_seed + self.used),
            )
            trace: Trace = recorder.trace
            self.journal.record(key, not trace.success and trace.failure_mode == self.mode)
        self.used += 1
        return bool(self.journal[key])

    def survives(self, values: Values, axis: str, action: str) -> bool:
        """Whether the failure is still validated under ``values``."""
        point = PerturbationPoint(values=values)
        key = content_id(point)
        if key in self.tried:
            return self.tried[key]
        looks = (1,) if self.deterministic else self.rule.looks
        if self.used + looks[-1] > self.budget:
            self.exhausted = True
            raise _BudgetExhaustedError
        hits = attempts = 0
        verdict: ValidationVerdict | None = None
        for look in looks:
            while attempts < look:
                hits += self._fails(values)
                attempts += 1
            if self.deterministic:
                verdict = ValidationVerdict.VALIDATED if hits else ValidationVerdict.REJECTED
            else:
                verdict = decide(self.rule, self.limit, hits, look)
            if verdict is not None:
                break
        verdict = verdict or ValidationVerdict.FLAKY
        accepted = verdict is ValidationVerdict.VALIDATED
        self.tried[key] = accepted
        self.steps.append(
            MinimizationStep(
                axis=axis,
                action=action,
                point=point,
                hits=hits,
                attempts=attempts,
                verdict=verdict,
                accepted=accepted,
            )
        )
        self.progress(
            f"{action} {axis} -> {values[axis]}: failed again in {hits}/{attempts}, "
            f"{'still fails' if accepted else 'needed'}"
        )
        return accepted

    def run(self, space: PerturbationSpace, start: Values, halvings: int) -> Values:
        current = {a.name: start.get(a.name, a.nominal) for a in space.axes}
        try:
            removed = True
            while removed:
                removed = False
                for axis in _changed(space, current):
                    trial = {**current, axis.name: axis.nominal}
                    if self.survives(trial, axis.name, "remove"):
                        current, removed = trial, True
            for axis in _changed(space, current):
                if axis.kind is AxisKind.CATEGORICAL:
                    continue
                good, bad = float(axis.nominal), float(current[axis.name])
                for _ in range(halvings):
                    middle = _halfway(axis, good, bad)
                    if middle is None:
                        break
                    trial = {**current, axis.name: middle}
                    if self.survives(trial, axis.name, "shrink"):
                        current, bad = trial, float(middle)
                    else:
                        good = float(middle)
        except _BudgetExhaustedError:
            self.progress("rerun budget used up; keeping the smallest condition so far")
        return current


def _record_child(search: _Search, store: CapsuleStore, values: Values) -> LoadedCapsule | None:
    """Record one failure under the smaller condition, with noise the search did not use."""
    stack = search.stack
    key = "child"
    if key in search.journal:
        return store.get(str(search.journal[key]))
    for attempt in range(search.rule.looks[-1]):
        session = CaptureSession(
            describe_adapters(stack.env, stack.policy, search.capsule.manifest.capabilities),
            stack.oracles,
            store=None,
            failure_source="minimization",
            stack_name=stack.name,
            parent_id=search.capsule.capsule_id,
        )
        rollout(
            stack.env,
            stack.policy,
            search.spec(values, f"minimized-{attempt}"),
            session,
            eval_id=search.capsule.manifest.source.eval_id,
            control=RolloutControl(policy_noise_seed=search.noise_seed + search.budget + attempt),
        )
        draft = session.draft
        if draft is None or draft.manifest.outcome.success:
            continue
        if draft.manifest.outcome.failure_mode == search.mode:
            child = store.add(draft, actor=ACTOR)
            search.journal.record(key, child.capsule_id)
            return child
    return None


def _describe(space: PerturbationSpace, values: Values) -> str:
    changed = _changed(space, values)
    if not changed:
        return "no perturbation (the starting scene is enough)"
    return ", ".join(
        f"{a.name}={v:g}" if isinstance(v := values[a.name], float) else f"{a.name}={v}"
        for a in changed
    )


def minimize_capsule(
    stack: Stack,
    store: CapsuleStore,
    capsule: LoadedCapsule,
    *,
    baseline: Baseline,
    baseline_ref: str,
    rule: ValidationRule | None = None,
    budget: int = 200,
    halvings: int = 3,
    resume: bool = False,
    progress: Callable[[str], None] = _silent,
) -> tuple[MinimizationReport, str]:
    """Search, record the smaller condition, validate it, and store the report with its ID."""
    rule = rule or ValidationRule()
    require_minimizable(store, capsule)
    m = capsule.manifest
    assert m.perturbation_space is not None
    assert m.perturbation_point is not None
    if not stack.env.capabilities().restageable_initial_condition:
        raise NotMinimizableError(f"stack {stack.name!r} cannot repeat a starting scene")
    mismatch = baseline_mismatch(baseline, stack, m)
    if mismatch:
        raise NotMinimizableError(f"the baseline does not fit: {mismatch}")
    oracle = m.outcome.oracle
    if oracle is not None and oracle not in {"task_outcome", *(o.name for o in stack.oracles)}:
        raise NotMinimizableError(f"stack {stack.name!r} does not have the {oracle!r} oracle")

    mode = str(m.outcome.failure_mode or m.outcome.termination_reason)
    limit = threshold(rule, baseline.failure_modes.get(mode, 0), baseline.episodes)
    header: dict[str, JsonValue] = {
        "capsule": capsule.capsule_id,
        "policy": content_id(stack.policy.identity()),
        "baseline": baseline_ref,
        "rule": rule.model_dump(mode="json"),
        "budget": budget,
        "halvings": halvings,
    }
    search = _Search(
        stack=stack,
        capsule=capsule,
        rule=rule,
        limit=limit,
        mode=mode,
        budget=budget,
        journal=Journal(
            store.root / "experiments" / f"minimize-{capsule.capsule_id[:16]}.jsonl",
            header,
            resume=resume,
        ),
        progress=progress,
        deterministic=repeats_exactly(stack),
    )
    space = m.perturbation_space
    start: Values = {a.name: m.perturbation_point.values.get(a.name, a.nominal) for a in space.axes}
    found = search.run(space, start, halvings)

    child_id = child_validation = None
    child_verdict: ValidationVerdict | None = None
    before, after = _describe(space, start), _describe(space, found)
    if found == start:
        status = MinimizationStatus.ALREADY_MINIMAL
        summary = f"no smaller condition was shown to fail; it still needs {before}."
    else:
        status = MinimizationStatus.NOT_CONFIRMED
        summary = f"{before} -> {after}, but the failure did not come back to be recorded."
        child = _record_child(search, store, found)
        if child is not None:
            child_id = child.capsule_id
            if store.state(child_id) is LifecycleState.CANDIDATE:
                validate_capsules(
                    stack,
                    store,
                    [child],
                    baseline=baseline,
                    baseline_ref=baseline_ref,
                    rule=rule,
                    resume=True,
                    progress=progress,
                )
            child_validation = str(store.history(child_id)[-1].evidence["validation"])
            result = store.get_validation(child_validation)
            child_verdict = result.verdict
            summary = f"{before} -> {after}; validated again: {result.summary}"
            if result.verdict is ValidationVerdict.VALIDATED:
                status = MinimizationStatus.MINIMIZED
    if search.exhausted:
        summary += " The rerun budget ended the search early."
    report = MinimizationReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stack=stack.name,
        capsule_id=capsule.capsule_id,
        status=status,
        child_id=child_id,
        child_verdict=child_verdict,
        child_validation=child_validation,
        rule=rule,
        baseline_ref=baseline_ref,
        threshold=limit,
        original=PerturbationPoint(values=start),
        minimized=PerturbationPoint(values=found),
        steps=tuple(search.steps),
        rollouts=search.used,
        budget=budget,
        budget_exhausted=search.exhausted,
        summary=summary,
    )
    ref = store.save_minimization(report)
    if status is MinimizationStatus.MINIMIZED:
        store.transition(
            capsule.capsule_id,
            LifecycleState.MINIMIZED,
            actor=ACTOR,
            evidence={"minimization": ref, "child": child_id, "summary": summary},
        )
    return report, ref
