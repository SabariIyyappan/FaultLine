"""Compare the old and the new checkpoint on the same episodes, and decide."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import JsonValue

from faultline.adapters import EpisodeSpec
from faultline.experiments.journal import Journal
from faultline.ids import content_id, short_id
from faultline.rollout import NullObserver, RolloutControl, rollout
from faultline.schema import (
    GroupKind,
    GroupResult,
    LifecycleState,
    PerturbationPoint,
    PolicyIdentity,
    RepairLineage,
    RepairPlan,
    VerificationReport,
    VerificationRule,
    VerificationVerdict,
)
from faultline.stacks import Stack
from faultline.stats import holm, mcnemar_exact, paired_change
from faultline.store.index import CapsuleStore

ACTOR = "faultline verify"
NOISE_BASE = 7_000_000
"""Apart from the noise of captures (episode seeds), validations, and searches."""


class VerificationError(RuntimeError):
    """The plan does not fit the checkpoints or the capsules' states."""


@dataclass(frozen=True)
class _Group:
    name: str
    kind: GroupKind
    point: PerturbationPoint
    capsule_id: str | None = None
    seed: int | None = None
    initial_state_id: str | None = None


def _silent(message: str) -> None:
    del message


def _groups(plan: RepairPlan) -> list[_Group]:
    found = [
        _Group(
            f"capsule {short_id(t.capsule_id)}",
            GroupKind.CAPSULE,
            t.point,
            t.capsule_id,
            t.seed,
            t.initial_state_id,
        )
        for t in plan.targets
    ]
    seen: set[str] = set()
    for t in plan.targets:
        if (key := content_id(t.point)) not in seen:
            seen.add(key)
            found.append(_Group(f"region {short_id(t.capsule_id)}", GroupKind.REGION, t.point))
    found += [_Group(f"held-out {h.name}", GroupKind.HELD_OUT, h.point) for h in plan.held_out]
    return [*found, _Group("clean", GroupKind.CLEAN, plan.space.nominal_point())]


def _result(group: _Group, base: Sequence[bool], repaired: Sequence[bool]) -> GroupResult:
    """Counts of one group. ``base`` and ``repaired`` say which episodes failed."""
    fixed = sum(b and not r for b, r in zip(base, repaired, strict=True))
    broken = sum(r and not b for b, r in zip(base, repaired, strict=True))
    interval = paired_change(fixed, broken, len(base))
    return GroupResult(
        name=group.name,
        kind=group.kind,
        capsule_id=group.capsule_id,
        point=group.point,
        pairs=len(base),
        base_failures=sum(base),
        repaired_failures=sum(repaired),
        fixed=fixed,
        broken=broken,
        change=(broken - fixed) / len(base),
        change_low=interval.low,
        change_high=interval.high,
        p_better=mcnemar_exact(fixed, broken),
        p_worse=mcnemar_exact(broken, fixed),
        improved=False,
        worse=False,
    )


def judge(
    groups: Sequence[GroupResult], rule: VerificationRule
) -> tuple[list[GroupResult], VerificationVerdict]:
    """Correct the p-values and apply the rule of ADR 0015."""
    tested = [i for i, g in enumerate(groups) if g.kind is not GroupKind.CLEAN]
    adjusted = dict(zip(tested, holm([groups[i].p_better for i in tested]), strict=True))
    judged: list[GroupResult] = []
    for i, group in enumerate(groups):
        p_better = adjusted.get(i, group.p_better)
        judged.append(
            group.model_copy(
                update={
                    "p_better": p_better,
                    "improved": p_better <= rule.alpha,
                    "worse": group.p_worse <= rule.alpha,
                }
            )
        )
    capsules = [g for g in judged if g.kind is GroupKind.CAPSULE]
    clean = [g for g in judged if g.kind is GroupKind.CLEAN]
    if any(g.worse for g in [*capsules, *clean]):
        return judged, VerificationVerdict.REGRESSED
    fixed = bool(capsules) and all(g.improved for g in capsules)
    kept = bool(clean) and all(g.change <= rule.clean_margin for g in clean)
    return judged, VerificationVerdict.VERIFIED if fixed and kept else VerificationVerdict.NOT_SHOWN


def _summary(groups: Sequence[GroupResult], verdict: VerificationVerdict) -> str:
    parts = [
        f"{g.name}: {g.base_failures} -> {g.repaired_failures} of {g.pairs} failed" for g in groups
    ]
    return f"{verdict.value.replace('_', ' ')}. " + "; ".join(parts) + "."


def _same_but_checkpoint(base: PolicyIdentity, repaired: PolicyIdentity) -> bool:
    ignored = {"checkpoint", "revision", "processor_revision", "content_hash"}
    return base.model_dump(exclude=ignored) == repaired.model_dump(exclude=ignored)


def verify_repair(
    plan: RepairPlan,
    base: Stack,
    repaired: Stack,
    store: CapsuleStore,
    *,
    lineage: RepairLineage | None = None,
    resume: bool = False,
    progress: Callable[[str], None] = _silent,
) -> tuple[VerificationReport, str]:
    """Run every group with both checkpoints, decide, and move the capsules on."""
    plan_id = content_id(plan)
    old, new = base.policy.identity(), repaired.policy.identity()
    if content_id(old) != content_id(plan.base_policy):
        raise VerificationError("the old checkpoint, its versions, or its device changed")
    if content_id(old) == content_id(new):
        raise VerificationError("both checkpoints are the same")
    if not _same_but_checkpoint(old, new):
        raise VerificationError("the two policies differ in more than the checkpoint")
    for stack in (base, repaired):
        identity = stack.env.identity().model_copy(
            update={"env_seed": None, "initial_state_id": None}
        )
        if content_id(identity) != content_id(plan.env_identity):
            raise VerificationError("the environment is not the one in the plan")
    if lineage is not None and lineage.plan_id != plan_id:
        raise VerificationError("the training data was made for another plan")
    for target in plan.targets:
        state = store.state(target.capsule_id)
        if state not in (LifecycleState.PROMOTED, LifecycleState.REGRESSED):
            raise VerificationError(f"{short_id(target.capsule_id)} is {state.value}, not promoted")

    header: dict[str, JsonValue] = {
        "plan": plan_id,
        "old": content_id(old),
        "new": content_id(new),
    }
    journal = Journal(
        store.root / "experiments" / f"verify-{plan_id[:16]}-{content_id(new)[:8]}.jsonl",
        header,
        resume=resume,
    )
    states = list(base.initial_state_ids)
    results: list[GroupResult] = []
    for number, group in enumerate(_groups(plan)):
        failed: dict[str, list[bool]] = {"old": [], "new": []}
        for i in range(plan.episodes):
            own_scene = group.seed is not None
            spec = EpisodeSpec(
                episode_id=f"verify-{number}-{i}",
                seed=group.seed if group.seed is not None else plan.base_seed + i,
                initial_state_id=group.initial_state_id
                if own_scene
                else (states[i % len(states)] if states else None),
                perturbation_point=group.point,
                max_steps=plan.max_steps,
            )
            control = RolloutControl(policy_noise_seed=NOISE_BASE + 10_000 * number + i)
            for side, stack in (("old", base), ("new", repaired)):
                key = f"{group.name}/{i}/{side}"
                if key not in journal:
                    outcome = rollout(
                        stack.env,
                        stack.policy,
                        spec,
                        NullObserver(),
                        eval_id="verify",
                        control=control,
                    )
                    journal.record(key, not outcome.success)
                failed[side].append(bool(journal[key]))
        result = _result(group, failed["old"], failed["new"])
        progress(
            f"{group.name}: {result.base_failures} -> {result.repaired_failures} "
            f"of {result.pairs} failed"
        )
        results.append(result)

    judged, verdict = judge(results, plan.rule)
    report = VerificationReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stack=plan.stack,
        plan_id=plan_id,
        plan=plan,
        repaired_policy=new,
        lineage=lineage,
        groups=tuple(judged),
        verdict=verdict,
        summary=_summary(judged, verdict),
    )
    ref = store.save_verification(report)
    end = (
        LifecycleState.VERIFIED
        if verdict is VerificationVerdict.VERIFIED
        else LifecycleState.REGRESSED
    )
    evidence: dict[str, JsonValue] = {
        "verification": ref,
        "plan": plan_id,
        "checkpoint": new.checkpoint,
        "summary": report.summary,
    }
    for target in plan.targets:
        for state in (LifecycleState.REPAIRED, end):
            store.transition(target.capsule_id, state, actor=ACTOR, evidence=evidence)
    return report, ref
