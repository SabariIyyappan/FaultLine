"""Rerun captured failures with fresh noise and record what they turn out to be."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import JsonValue

from faultline.capabilities import cap_level
from faultline.experiments.journal import Journal
from faultline.ids import content_id, short_id
from faultline.oracles import TaskOutcomeOracle
from faultline.replay import policy_rerun, prepare, require_policy_rerun
from faultline.replay.evidence import samples_noise
from faultline.schema import (
    AttemptKind,
    Baseline,
    LifecycleState,
    ReproductionLevel,
    ReproductionResult,
    ValidationReport,
    ValidationRule,
    ValidationVerdict,
)
from faultline.stacks import Stack
from faultline.stats import benjamini_hochberg, wilson_interval
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.validation.baseline import baseline_mismatch
from faultline.validation.rule import decide, sequential_p_value, threshold

Progress = Callable[[str], None]
ACTOR = "faultline validate"


class NotValidatableError(RuntimeError):
    """The capsule, its state, or the baseline does not allow a validation."""


def _silent(message: str) -> None:
    del message


def _problem(store: CapsuleStore, capsule: LoadedCapsule) -> str | None:
    manifest = capsule.manifest
    state = store.state(capsule.capsule_id)
    if manifest.outcome.success:
        return "it recorded a success, not a failure"
    # Flaky is final too: alone, the same attempts would escape the correction for many.
    if state is not LifecycleState.CANDIDATE:
        return f"it is already {state.value}"
    if manifest.episode.start_step != 0:
        return (
            f"its recording starts at step {manifest.episode.start_step}, so its failure rate "
            "cannot be compared with whole clean episodes"
        )
    return None


def require_validatable(store: CapsuleStore, capsules: Sequence[LoadedCapsule]) -> None:
    """Raise unless every capsule can be validated. Needs no stack."""
    ids = [c.capsule_id for c in capsules]
    if len(set(ids)) != len(ids):
        raise NotValidatableError("the same capsule was given more than once")
    for capsule in capsules:
        problem = _problem(store, capsule)
        if problem:
            raise NotValidatableError(f"cannot validate {short_id(capsule.capsule_id)}: {problem}")
        require_policy_rerun(capsule)


def repeats_exactly(stack: Stack) -> bool:
    """Whether every rerun of a capsule gives the same episode on this stack."""
    return (
        not samples_noise(stack.policy)
        and stack.policy.capabilities().deterministic_inference
        and stack.env.capabilities().deterministic_physics
    )


@dataclass(frozen=True)
class _Evidence:
    reproduced: list[bool]
    verdict: ValidationVerdict
    level: ReproductionLevel


def _rerun_until_decided(
    stack: Stack,
    store: CapsuleStore,
    capsule: LoadedCapsule,
    rule: ValidationRule,
    limit: float,
    *,
    resume: bool,
    progress: Progress,
) -> _Evidence:
    """Attempts depend only on the capsule and the setup, so a repeat gives the same answer."""
    noise_seed = int(capsule.capsule_id[:12], 16)
    header: dict[str, JsonValue] = {
        "capsule": capsule.capsule_id,
        "policy": content_id(stack.policy.identity()),
        "env": content_id(
            stack.env.identity().model_copy(update={"env_seed": None, "initial_state_id": None})
        ),
        "noise_seed": noise_seed,
    }
    journal = Journal(
        store.root / "experiments" / f"validate-{capsule.capsule_id[:16]}.jsonl",
        header,
        resume=resume,
    )
    reproduced: list[bool] = []
    for look in rule.looks:
        while len(reproduced) < look:
            i = len(reproduced)
            key = f"attempt/{i}"
            if key not in journal:
                outcome = policy_rerun(
                    stack.env,
                    stack.policy,
                    capsule,
                    captured_noise=False,
                    base_noise_seed=noise_seed + i,
                    oracles=stack.oracles,
                )
                journal.record(key, outcome.reproduced[0])
            reproduced.append(bool(journal[key]))
        verdict = decide(rule, limit, sum(reproduced), look)
        progress(
            f"{short_id(capsule.capsule_id)}: failed again in {sum(reproduced)}/{look} reruns, "
            f"{verdict.value if verdict else 'undecided'}"
        )
        if verdict is not None:
            break
    else:
        verdict = ValidationVerdict.FLAKY
    level = (
        ReproductionLevel.STATISTICAL_REPRODUCTION
        if verdict is ValidationVerdict.VALIDATED
        else ReproductionLevel.NOT_REPRODUCED
    )
    return _Evidence(reproduced, verdict, level)


def _rerun_once(stack: Stack, capsule: LoadedCapsule) -> _Evidence:
    outcome = policy_rerun(stack.env, stack.policy, capsule, oracles=stack.oracles)
    verdict = ValidationVerdict.VALIDATED if outcome.reproduced[0] else ValidationVerdict.REJECTED
    return _Evidence(outcome.reproduced, verdict, outcome.result.level)


def _summary(
    evidence: _Evidence, verdict: ValidationVerdict, deterministic: bool, rate: float, limit: float
) -> str:
    hits, n = sum(evidence.reproduced), len(evidence.reproduced)
    if deterministic:
        again = "it fails again" if hits else "it does not fail again"
        return f"{again}; every rerun of this stack is the same, so one decides."
    interval = wilson_interval(hits, n)
    text = (
        f"failed again in {hits}/{n} reruns (95% CI {interval.low:.2f}-{interval.high:.2f}); "
        f"clean rate {rate:.2f}, needed above {limit:.2f}."
    )
    if verdict is ValidationVerdict.FLAKY and evidence.verdict is ValidationVerdict.VALIDATED:
        text += " It passes alone, but not when corrected for the capsules validated with it."
    elif verdict is ValidationVerdict.FLAKY:
        text += " Neither clearly above nor below."
    elif verdict is ValidationVerdict.REJECTED:
        text += " Not worse than normal for this task."
    return text


def _record(
    store: CapsuleStore, capsule: LoadedCapsule, evidence: _Evidence, report: ValidationReport
) -> None:
    ref = store.save_validation(report)
    level = cap_level(evidence.level, capsule.manifest.capabilities)
    if report.verdict is not ValidationVerdict.VALIDATED and not report.deterministic:
        level = ReproductionLevel.NOT_REPRODUCED
    hits = sum(evidence.reproduced)
    store.record_attempt(
        ReproductionResult(
            capsule_id=capsule.capsule_id,
            kind=AttemptKind.POLICY_RERUN,
            level=level,
            attempts=len(evidence.reproduced),
            outcome_reproductions=hits,
            failure_mode_reproductions=hits,
            used_captured_stochastic_input=False,
            notes=f"validation {ref}",
        )
    )
    details: dict[str, JsonValue] = {"validation": ref, "summary": report.summary}
    target = LifecycleState(report.verdict.value)
    if store.state(capsule.capsule_id) is not target:
        store.transition(capsule.capsule_id, target, actor=ACTOR, evidence=details)
    if target is LifecycleState.VALIDATED and level is not ReproductionLevel.NOT_REPRODUCED:
        store.transition(
            capsule.capsule_id,
            LifecycleState.CONFIRMED,
            actor=ACTOR,
            evidence={**details, "reproduction_level": level.value},
        )


def validate_capsules(
    stack: Stack,
    store: CapsuleStore,
    capsules: Sequence[LoadedCapsule],
    *,
    baseline: Baseline,
    baseline_ref: str,
    rule: ValidationRule | None = None,
    resume: bool = False,
    progress: Progress = _silent,
) -> list[ValidationReport]:
    """Validate ``capsules`` together, then record every verdict and move the capsules on."""
    rule = rule or ValidationRule()
    require_validatable(store, capsules)
    known = {TaskOutcomeOracle.name, None, *(o.name for o in stack.oracles)}
    for capsule in capsules:
        oracle = capsule.manifest.outcome.oracle
        if oracle not in known:
            raise NotValidatableError(
                f"cannot validate {short_id(capsule.capsule_id)}: it was flagged by the {oracle!r} "
                f"oracle, which stack {stack.name!r} does not have"
            )
        mismatch = baseline_mismatch(baseline, stack, capsule.manifest)
        if mismatch:
            raise NotValidatableError(
                f"the baseline does not fit {short_id(capsule.capsule_id)}: {mismatch}"
            )

    deterministic = repeats_exactly(stack)
    modes = [str(prepare(c, stack.oracles).trace.failure_mode) for c in capsules]
    counts = [baseline.failure_modes.get(mode, 0) for mode in modes]
    limits = [threshold(rule, count, baseline.episodes) for count in counts]
    evidence: list[_Evidence] = []
    for capsule, limit in zip(capsules, limits, strict=True):
        evidence.append(
            _rerun_once(stack, capsule)
            if deterministic
            else _rerun_until_decided(
                stack, store, capsule, rule, limit, resume=resume, progress=progress
            )
        )

    p_values = [
        sequential_p_value(rule, limit, e.reproduced)
        for limit, e in zip(limits, evidence, strict=True)
    ]
    passes = [True] * len(capsules) if deterministic else benjamini_hochberg(p_values, rule.alpha)
    reports: list[ValidationReport] = []
    for i, capsule in enumerate(capsules):
        verdict = evidence[i].verdict
        if verdict is ValidationVerdict.VALIDATED and not passes[i]:
            verdict = ValidationVerdict.FLAKY
        rate = counts[i] / baseline.episodes
        report = ValidationReport(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            stack=stack.name,
            capsule_id=capsule.capsule_id,
            failure_mode=modes[i],
            rule=rule,
            baseline_ref=baseline_ref,
            baseline_rate=rate,
            threshold=limits[i],
            deterministic=deterministic,
            hits=sum(evidence[i].reproduced),
            attempts=len(evidence[i].reproduced),
            p_value=None if deterministic else p_values[i],
            candidates=len(capsules),
            verdict=verdict,
            summary=_summary(evidence[i], verdict, deterministic, rate, limits[i]),
        )
        _record(store, capsule, evidence[i], report)
        reports.append(report)
    return reports
