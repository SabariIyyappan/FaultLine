"""Run a checkpoint on the fixed failures and on clean episodes, and decide."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import JsonValue

from faultline.adapters import EpisodeSpec
from faultline.experiments.journal import Journal
from faultline.gate.rule import decide_case, decide_clean, overall
from faultline.ids import content_id, short_id
from faultline.rollout import NullObserver, RolloutControl, rollout
from faultline.schema import (
    CleanComparison,
    EnvIdentity,
    GateCase,
    GateReport,
    GateRule,
    GateVerdict,
    GroupKind,
    GroupResult,
    LifecycleState,
    OtherCase,
    PolicyIdentity,
    RepairTarget,
    VerificationReport,
)
from faultline.stacks import Stack
from faultline.stats import mcnemar_exact, paired_change
from faultline.store.index import CapsuleStore
from faultline.validation import repeats_exactly

CLEAN_SEED = 4_000_000
CLEAN_NOISE = 8_000_000
"""Apart from the seeds of captures, baselines (1,000,000), and repairs (2,000,000; 7,000,000)."""

Progress = Callable[[str], None]


class GateError(RuntimeError):
    """The two stacks cannot be compared."""


def _silent(message: str) -> None:
    del message


@dataclass(frozen=True)
class _Fixed:
    """A verified case with the evidence that it was fixed."""

    name: str
    capsule_id: str
    ref: str
    report: VerificationReport
    target: RepairTarget
    group: GroupResult

    @property
    def bar(self) -> float:
        return (self.group.base_failures + self.group.repaired_failures) / (2 * self.group.pairs)


def _setup(identity: EnvIdentity) -> EnvIdentity:
    """The environment without what belongs to one episode."""
    return identity.model_copy(update={"env_seed": None, "initial_state_id": None})


def _name(store: CapsuleStore, capsule_id: str) -> str:
    return ", ".join(store.aliases(capsule_id)) or short_id(capsule_id)


def _load_fixed(store: CapsuleStore, capsule_id: str, name: str) -> _Fixed:
    """The latest verification of a verified capsule. Raises if the evidence is not there."""
    ref = next(
        (
            str(t.evidence["verification"])
            for t in reversed(store.history(capsule_id))
            if t.to_state is LifecycleState.VERIFIED and "verification" in t.evidence
        ),
        None,
    )
    if ref is None:
        raise ValueError("its history names no verification report")
    report = store.get_verification(ref)
    targets = [t for t in report.plan.targets if t.capsule_id == capsule_id]
    groups = [
        g for g in report.groups if g.kind is GroupKind.CAPSULE and g.capsule_id == capsule_id
    ]
    if not targets or not groups:
        raise ValueError("its verification report does not contain it")
    return _Fixed(name, capsule_id, ref, report, targets[0], groups[0])


def _changed(then: EnvIdentity, now: EnvIdentity) -> tuple[str, ...]:
    """Library versions that differ from those of the verification."""
    names = sorted({*then.versions, *now.versions})
    notes = [
        f"{n}: {then.versions.get(n, 'none')} -> {now.versions.get(n, 'none')}"
        for n in names
        if then.versions.get(n) != now.versions.get(n)
    ]
    if then.image_digest != now.image_digest:
        notes.append("container image changed")
    return tuple(notes)


def _obstacle(stack: Stack, fixed: _Fixed) -> str | None:
    """Why the case cannot run on this stack, or ``None`` if it can."""
    then, now = fixed.report.plan.env_identity, _setup(stack.env.identity())
    for part in ("task_version", "reset_mode"):
        old, new = getattr(then, part), getattr(now, part)
        if old != new:
            return f"the {part.replace('_', ' ')} changed from {old!r} to {new!r}"
    space = stack.env.perturbation_space()
    if space is None:
        return "the stack no longer has perturbations"
    try:
        space.validate_point(fixed.target.point)
    except ValueError as error:
        return str(error)
    start = fixed.target.initial_state_id
    if start is not None and stack.initial_state_ids and start not in stack.initial_state_ids:
        return f"the stack no longer has initial state {start!r}"
    return None


def _failed(stack: Stack, spec: EpisodeSpec, noise_seed: int) -> bool:
    control = RolloutControl(policy_noise_seed=noise_seed)
    outcome = rollout(
        stack.env, stack.policy, spec, NullObserver(), eval_id="gate", control=control
    )
    return not outcome.success


def _why(error: Exception) -> str:
    return f"it could not run: {type(error).__name__}: {error}"


def _run_case(
    stack: Stack,
    fixed: _Fixed,
    rule: GateRule,
    journal: Journal,
    *,
    cases: int,
    progress: Progress,
) -> tuple[int, int, GateVerdict]:
    # Digits that the validation of this capsule did not use for its noise.
    noise_seed = int(fixed.capsule_id[12:24], 16)
    looks = (1,) if repeats_exactly(stack) else rule.looks
    failures = attempts = 0
    for look in looks:
        while attempts < look:
            key = f"case/{fixed.capsule_id}/{attempts}"
            if key not in journal:
                spec = EpisodeSpec(
                    episode_id=f"gate-{short_id(fixed.capsule_id)}-{attempts}",
                    seed=fixed.target.seed,
                    initial_state_id=fixed.target.initial_state_id,
                    perturbation_point=fixed.target.point,
                    max_steps=fixed.report.plan.max_steps,
                )
                journal.record(key, _failed(stack, spec, noise_seed + attempts))
            failures += bool(journal[key])
            attempts += 1
        if looks == (1,):  # every rerun would be the same
            verdict = GateVerdict.BLOCKED if failures else GateVerdict.PASSED
        else:
            verdict = decide_case(rule, fixed.bar, failures, attempts, cases=cases)
        progress(f"{fixed.name}: failed {failures}/{attempts}, {_word(verdict)}")
        if verdict is not None:
            return failures, attempts, verdict
    return failures, attempts, GateVerdict.CANNOT_TELL


def _word(verdict: GateVerdict | None) -> str:
    return {
        None: "undecided",
        GateVerdict.PASSED: "still fixed",
        GateVerdict.BLOCKED: "the failure is back",
        GateVerdict.CANNOT_TELL: "cannot tell",
    }[verdict]


def _judge_case(
    stack: Stack,
    fixed: _Fixed,
    rule: GateRule,
    journal: Journal,
    *,
    cases: int,
    progress: Progress,
) -> GateCase:
    failures = attempts = 0
    verdict = GateVerdict.CANNOT_TELL
    reason = _obstacle(stack, fixed)
    if reason is None:
        try:
            failures, attempts, verdict = _run_case(
                stack, fixed, rule, journal, cases=cases, progress=progress
            )
            reason = f"{_word(verdict)}: failed {failures} of {attempts} (bar {fixed.bar:.0%})"
        # One broken case must neither hide the others nor look like a pass.
        except Exception as error:
            reason = _why(error)
    return GateCase(
        name=fixed.name,
        capsule_id=fixed.capsule_id,
        verification=fixed.ref,
        broken_rate=fixed.group.base_failures / fixed.group.pairs,
        fixed_rate=fixed.group.repaired_failures / fixed.group.pairs,
        bar=fixed.bar,
        failures=failures,
        attempts=attempts,
        verdict=verdict,
        reason=reason,
        notes=_changed(fixed.report.plan.env_identity, _setup(stack.env.identity())),
    )


def _clean_failures(stack: Stack, rule: GateRule, journal: Journal) -> list[bool]:
    states = list(stack.initial_state_ids)
    found: list[bool] = []
    for i in range(rule.clean_episodes):
        key = f"clean/{i}"
        if key not in journal:
            spec = EpisodeSpec(
                episode_id=f"gate-clean-{i}",
                seed=CLEAN_SEED + i,
                initial_state_id=states[i % len(states)] if states else None,
                max_steps=stack.max_steps,
            )
            journal.record(key, _failed(stack, spec, CLEAN_NOISE + i))
        found.append(bool(journal[key]))
    return found


def _compare_clean(
    candidate: Stack,
    reference: Stack,
    rule: GateRule,
    journal: Journal,
    reference_journal: Journal,
    *,
    cases: int,
    progress: Progress,
) -> CleanComparison:
    try:
        new = _clean_failures(candidate, rule, journal)
        old = _clean_failures(reference, rule, reference_journal)
    except Exception as error:
        failed = None if rule.clean_limit is None else GateVerdict.CANNOT_TELL
        return CleanComparison(pairs=0, verdict=failed, reason=_why(error))
    fixed = sum(o and not n for o, n in zip(old, new, strict=True))
    broken = sum(n and not o for o, n in zip(old, new, strict=True))
    pairs = len(new)
    interval = paired_change(fixed, broken, pairs)
    verdict = decide_clean(rule, fixed, broken, pairs, cases=cases)
    change = (broken - fixed) / pairs
    says = {
        None: "reported only",
        GateVerdict.PASSED: "within the limit",
        GateVerdict.BLOCKED: "worse than the limit",
        GateVerdict.CANNOT_TELL: "may exceed the limit",
    }[verdict]
    reason = (
        f"{says}: {sum(old)} -> {sum(new)} of {pairs} failed "
        f"({change:+.0%}, 95% CI {interval.low:+.0%} to {interval.high:+.0%})"
    )
    progress(f"clean episodes: {reason}")
    return CleanComparison(
        pairs=pairs,
        reference_failures=sum(old),
        candidate_failures=sum(new),
        change=change,
        change_low=interval.low,
        change_high=interval.high,
        p_worse=mcnemar_exact(broken, fixed),
        verdict=verdict,
        reason=reason,
    )


def _select(
    store: CapsuleStore, stack: Stack
) -> tuple[list[_Fixed], list[GateCase], list[OtherCase]]:
    """Fixed cases of this stack and task, fixed cases without evidence, and all the rest."""
    env = stack.env.identity()
    here = (env.benchmark, env.suite, env.task)
    fixed: list[_Fixed] = []
    unusable: list[GateCase] = []
    others: list[OtherCase] = []
    for state in (LifecycleState.VERIFIED, LifecycleState.PROMOTED, LifecycleState.REGRESSED):
        for capsule_id in store.ids(state):
            name = _name(store, capsule_id)
            m = store.get(capsule_id).manifest
            reason = None
            if m.source.stack != stack.name:
                reason = f"belongs to stack {m.source.stack!r}"
            elif (m.env.benchmark, m.env.suite, m.env.task) != here:
                reason = f"belongs to task {m.env.task!r}"
            elif state is not LifecycleState.VERIFIED:
                reason = "known failure without an accepted fix"
            if reason is not None:
                others.append(
                    OtherCase(name=name, capsule_id=capsule_id, state=state, reason=reason)
                )
                continue
            try:
                fixed.append(_load_fixed(store, capsule_id, name))
            except (LookupError, ValueError) as error:
                unusable.append(
                    GateCase(
                        name=name,
                        capsule_id=capsule_id,
                        verification=None,
                        verdict=GateVerdict.CANNOT_TELL,
                        reason=f"no usable evidence of its fix: {error}",
                    )
                )
    return fixed, unusable, others


def _key(header: dict[str, JsonValue]) -> str:
    return hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest()[:16]


def _reference_journal(
    store: CapsuleStore, header: dict[str, JsonValue], policy: PolicyIdentity
) -> Journal:
    """Results of the reference are reused if its identity pins the weights."""
    pinned = policy.content_hash is not None or policy.revision is not None
    name = f"gate-reference-{_key(header)}.jsonl"
    return Journal(store.root / "experiments" / name, header, resume=pinned)


def _summary(cases: list[GateCase], clean: CleanComparison, verdict: GateVerdict) -> str:
    parts = [f"{c.name}: {c.reason}" for c in cases] or ["no fixed case to test"]
    return f"{verdict.value.replace('_', ' ')}. " + "; ".join([*parts, f"clean: {clean.reason}"])


def run_gate(
    candidate: Stack,
    reference: Stack,
    store: CapsuleStore,
    *,
    rule: GateRule | None = None,
    resume: bool = False,
    progress: Progress = _silent,
) -> tuple[GateReport, str]:
    """Judge ``candidate``. Never changes the state of a capsule."""
    rule = rule or GateRule()
    env = _setup(candidate.env.identity())
    if candidate.name != reference.name or env != _setup(reference.env.identity()):
        raise GateError("the candidate and the reference run on different environments")
    if (candidate.max_steps, tuple(candidate.initial_state_ids)) != (
        reference.max_steps,
        tuple(reference.initial_state_ids),
    ):
        raise GateError("the candidate and the reference have different clean episodes")
    new, old = candidate.policy.identity(), reference.policy.identity()

    fixed, cases, others = _select(store, candidate)
    count = len(fixed) + len(cases)
    header: dict[str, JsonValue] = {
        "stack": candidate.name,
        "env": content_id(env),
        "policy": content_id(new),
        "max_steps": candidate.max_steps,
        "initial_states": list[JsonValue](candidate.initial_state_ids),
    }
    journal = Journal(
        store.root / "experiments" / f"gate-{_key(header)}.jsonl", header, resume=resume
    )
    for case in fixed:
        cases.append(_judge_case(candidate, case, rule, journal, cases=count, progress=progress))
    same = content_id(new) == content_id(old)
    clean = _compare_clean(
        candidate,
        reference,
        rule,
        journal,
        journal if same else _reference_journal(store, {**header, "policy": content_id(old)}, old),
        cases=count,
        progress=progress,
    )
    # Without a fixed case nothing was guarded, so the gate must not look like a pass.
    decided = [] if clean.verdict is None else [clean.verdict]
    verdict = overall([c.verdict for c in cases] + decided)
    if not cases and verdict is GateVerdict.PASSED:
        verdict = GateVerdict.CANNOT_TELL
    report = GateReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stack=candidate.name,
        candidate=new,
        reference=old,
        env_identity=env,
        rule=rule,
        cases=tuple(cases),
        clean=clean,
        not_run=tuple(others),
        verdict=verdict,
        summary=_summary(cases, clean, verdict),
    )
    return report, store.save_gate(report)
