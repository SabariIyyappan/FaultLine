"""Measure how often a policy fails clean episodes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone

from pydantic import JsonValue

from faultline.campaign import episode_specs
from faultline.experiments.journal import Journal
from faultline.ids import content_id
from faultline.oracles import TaskOutcomeOracle
from faultline.rollout import rollout
from faultline.schema import Baseline, CapsuleManifest, EnvIdentity
from faultline.stacks import Stack
from faultline.store.index import CapsuleStore
from faultline.trace import Trace, TraceRecorder

UNKNOWN_MODE = "unknown"
BASE_SEED = 1_000_000


def _silent(message: str) -> None:
    del message


def _setup(identity: EnvIdentity) -> EnvIdentity:
    """The environment without what belongs to one episode."""
    return identity.model_copy(update={"env_seed": None, "initial_state_id": None})


def _modes(trace: Trace) -> list[str]:
    """How a failed episode ended, and what the oracles saw in it."""
    named = {v.failure_mode for v in trace.verdicts if v.is_failure and v.failure_mode}
    return sorted(named | {trace.termination_reason or UNKNOWN_MODE})


def measure_baseline(
    stack: Stack,
    store: CapsuleStore,
    *,
    episodes: int,
    base_seed: int = BASE_SEED,
    max_steps: int | None = None,
    resume: bool = False,
    progress: Callable[[str], None] = _silent,
) -> Baseline:
    """Run clean episodes, cycling the stack's initial states. Nothing is captured."""
    budget = max_steps or stack.max_steps
    env, policy = _setup(stack.env.identity()), stack.policy.identity()
    header: dict[str, JsonValue] = {
        "stack": stack.name,
        "env": content_id(env),
        "policy": content_id(policy),
        "episodes": episodes,
        "base_seed": base_seed,
        "max_steps": budget,
        "oracles": list[JsonValue](sorted(o.name for o in stack.oracles)),
    }
    journal = Journal(
        store.root / "experiments" / f"baseline-{stack.name}.jsonl", header, resume=resume
    )
    modes: Counter[str] = Counter()
    failed = 0
    specs = episode_specs(
        count=episodes,
        base_seed=base_seed,
        max_steps=budget,
        initial_state_ids=list(stack.initial_state_ids),
        prefix="baseline",
    )
    for number, spec in enumerate(specs, start=1):
        if spec.episode_id not in journal:
            recorder = TraceRecorder(stack.oracles)
            rollout(stack.env, stack.policy, spec, recorder, eval_id="baseline")
            trace = recorder.trace
            journal.record(spec.episode_id, None if trace.success else list(_modes(trace)))
            seen = "success" if trace.success else ", ".join(_modes(trace))
            progress(f"clean episode {number}/{episodes}: {seen}")
        found = journal[spec.episode_id]
        if isinstance(found, list):
            failed += 1
            modes.update(str(mode) for mode in found)
    return Baseline(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stack=stack.name,
        env_identity=env,
        policy_identity=policy,
        episodes=episodes,
        failure_modes=dict(sorted(modes.items())),
        failed=failed,
        oracles=tuple(sorted({TaskOutcomeOracle.name, *(o.name for o in stack.oracles)})),
        base_seed=base_seed,
        max_steps=budget,
    )


def baseline_mismatch(baseline: Baseline, stack: Stack, manifest: CapsuleManifest) -> str | None:
    """Why ``baseline`` cannot judge this capsule on this stack, or ``None`` if it can."""
    if content_id(baseline.policy_identity) != content_id(stack.policy.identity()):
        return "it was measured with another policy, policy version, or device"
    if content_id(baseline.env_identity) != content_id(_setup(stack.env.identity())):
        return "it was measured on another environment or environment version"
    if baseline.env_identity.task != manifest.env.task:
        return f"it was measured on task {baseline.env_identity.task!r}, not {manifest.env.task!r}"
    oracle = manifest.outcome.oracle
    if oracle is not None and oracle not in baseline.oracles:
        return f"it was measured without the {oracle!r} oracle, which flagged the capsule"
    if baseline.max_steps != manifest.episode.max_steps:
        return (
            f"it allowed {baseline.max_steps} steps per episode, and the capsule "
            f"{manifest.episode.max_steps}"
        )
    return None
