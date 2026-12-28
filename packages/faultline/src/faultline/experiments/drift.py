"""Drift bench: FaultLine against a careful team after the setup changed.

The protocol is fixed in ``docs/results/drift-bench-protocol.md``. In short:

* Failures are captured once, on a reference setup, with the policy drawing noise from its own
  library generator seeded per episode (:class:`~faultline.adapters.NativeRandomness`). That is
  what a team gets from saving a seed. The capsule records the noise that was actually drawn.
* Each later run is one *condition*: the same failures, rerun on whatever setup this process runs
  on (another device, another library version, ...). The condition's name is only a label; what
  really changed is recorded by comparing identities.
* Arms: A seed; B seed and initial state; C/D also the noise seed, and D also every observation and
  executed action (the careful team); E the capsule.
* Every closed-loop rerun starts at step 0.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, JsonValue

from faultline import __version__
from faultline.adapters import EpisodeSpec, FailureOracle
from faultline.campaign import episode_specs
from faultline.capture import CaptureSession, describe_adapters
from faultline.divergence.diagnose import DiagnoseMode, diagnose
from faultline.experiments.journal import Journal
from faultline.replay.engine import action_replay_control, prepare
from faultline.rollout import RolloutControl, rollout
from faultline.schema import ChannelLayer
from faultline.stacks import Stack
from faultline.stats import wilson_interval
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore
from faultline.trace import Trace, TraceRecorder

Progress = Callable[[str], None]

FRESH_NOISE_BASE = 7_000_001
"""Seeds of the fresh-noise reruns in arms A and B; never equal to an episode seed used here."""

DIFF_TOLERANCE = 1e-6
"""Largest absolute difference the careful team's diff treats as equal."""


def _silent(message: str) -> None:
    """Default progress sink."""


class Group(str, Enum):
    """Where two runs split, at the resolution the protocol scores."""

    ENVIRONMENT = "environment"
    POLICY = "policy"
    EXECUTION = "execution"


LAYER_GROUP: Mapping[ChannelLayer, Group] = {
    ChannelLayer.SCENE_STATE: Group.ENVIRONMENT,
    ChannelLayer.ROBOT_OBJECT_STATE: Group.ENVIRONMENT,
    ChannelLayer.OBSERVATION: Group.ENVIRONMENT,
    ChannelLayer.MODEL_INPUT: Group.POLICY,
    ChannelLayer.STOCHASTIC_INPUT: Group.POLICY,
    ChannelLayer.PREDICTED_ACTION: Group.POLICY,
    ChannelLayer.EXECUTED_ACTION: Group.EXECUTION,
}


# --- capture -----------------------------------------------------------------------------------


Delays = tuple[int, int]
"""Inclusive range of async arrival delays, in steps."""


def jitter(delays: Delays) -> Callable[[int], int]:
    """Arrival delays from the operating system's entropy: like network and GPU timing, no seed
    controls them, so only a recording can repeat them."""
    import random

    source = random.SystemRandom()
    return lambda _chunk: source.randint(delays[0], delays[1])


def capture_path(store: CapsuleStore, stack: Stack, delays: Delays | None = None) -> str:
    variant = f"-async{delays[0]}-{delays[1]}" if delays else ""
    return str(store.root / "experiments" / f"drift-{stack.name}{variant}-capture.jsonl")


def capture_failures(
    stack: Stack,
    store: CapsuleStore,
    *,
    failures: int,
    max_episodes: int,
    seed: int = 0,
    delays: Delays | None = None,
    resume: bool = False,
    progress: Progress = _silent,
) -> list[str]:
    """Run episodes with native seeding until ``failures`` failures are captured.

    Returns the capsule ids in capture order. The noise seed of each episode is its seed.
    """
    from pathlib import Path

    header: dict[str, JsonValue] = {
        "faultline_version": __version__,
        "stack": stack.name,
        "seed": seed,
        "failures": failures,
        "max_episodes": max_episodes,
        "noise": "native, seeded with the episode seed",
        "async_delays": list(delays) if delays else None,
    }
    journal = Journal(Path(capture_path(store, stack, delays)), header, resume=resume)
    session = CaptureSession(
        describe_adapters(stack.env, stack.policy),
        stack.oracles,
        store=store,
        failure_source="drift-bench",
        stack_name=stack.name,
    )
    specs = episode_specs(
        count=max_episodes,
        base_seed=seed,
        max_steps=stack.max_steps,
        initial_state_ids=list(stack.initial_state_ids),
        prefix="drift",
    )
    found: list[str] = []
    for done, spec in enumerate(specs, start=1):
        if len(found) >= failures:
            break
        key = f"episode/{spec.episode_id}"
        if key in journal:
            recorded = journal[key]
            if recorded is not None:
                found.append(str(recorded))
            continue
        started = time.monotonic()
        rollout(
            stack.env,
            stack.policy,
            spec,
            session,
            eval_id=f"drift-{seed}",
            control=RolloutControl(
                native_noise_seed=spec.seed,
                arrival_delay=jitter(delays) if delays else None,
            ),
        )
        result = session.results[-1]
        capsule = None if result.success else result.capsule
        if capsule is not None:
            found.append(capsule.capsule_id)
        journal.record(key, capsule.capsule_id if capsule is not None else None)
        progress(
            f"[capture] episode {done}: {'success' if result.success else 'failure'} "
            f"({len(found)}/{failures} failures, {time.monotonic() - started:.0f}s)"
        )
    return found


def captured_ids(store: CapsuleStore, stack: Stack, delays: Delays | None = None) -> list[str]:
    """Capsule ids written by :func:`capture_failures`, in capture order."""
    import json
    from pathlib import Path

    path = Path(capture_path(store, stack, delays))
    if not path.exists():
        raise FileNotFoundError(f"no drift capture for {stack.name} in {store.root}; run it first")
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    values = (json.loads(line)["value"] for line in lines if line.strip())
    return [str(value) for value in values if value is not None]


# --- the careful team's diff -------------------------------------------------------------------


def _differs(a: object, b: object) -> bool:
    if a is None or b is None:
        return a is not b
    x: NDArray[np.float64] = np.asarray(a, dtype=np.float64)
    y: NDArray[np.float64] = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return True
    if bool((np.isnan(x) != np.isnan(y)).any()):
        return True
    gap: NDArray[np.float64] = np.abs(x - y)
    gap = gap[~np.isnan(gap)]
    return bool(gap.size) and float(gap.max()) > DIFF_TOLERANCE


@dataclass(frozen=True)
class PlainDiff:
    """First step where the careful team's logs disagree, and what it would conclude."""

    step: int | None
    group: Group | None
    what: str
    layer: ChannelLayer | None = None


def plain_diff(original: Trace, rerun: Trace) -> PlainDiff:
    """Compare logged observations and executed actions step by step.

    This is all a team that kept observations and executed actions can do without FaultLine. If an
    observation differs first, it blames the environment; if an action differs while the
    observations matched, the policy.
    """
    observation_at: dict[int, tuple[Mapping[str, Any], Mapping[str, Any] | None]] = {}
    rerun_by_chunk = {r.key.chunk_index: r for r in rerun.inference}
    for record in original.inference:
        other = rerun_by_chunk.get(record.key.chunk_index)
        mine = original.observations.get(record.key.chunk_index)
        theirs = rerun.observations.get(other.key.chunk_index) if other else None
        observation_at[record.key.step] = (
            mine.arrays if mine else {},
            theirs.arrays if theirs else None,
        )
    base = original.steps[0].key.step if original.steps else 0
    for index, step in enumerate(original.steps):
        at = step.key.step
        if at in observation_at:
            mine, theirs = observation_at[at]
            if theirs is None:
                return PlainDiff(at - base, Group.ENVIRONMENT, "rerun ended earlier")
            for name in sorted({*mine, *theirs}):
                if _differs(mine.get(name), theirs.get(name)):
                    return PlainDiff(
                        at - base,
                        Group.ENVIRONMENT,
                        f"observation {name!r}",
                        ChannelLayer.OBSERVATION,
                    )
        if index >= len(rerun.steps):
            return PlainDiff(at - base, Group.ENVIRONMENT, "rerun ended earlier")
        if _differs(step.executed_action, rerun.steps[index].executed_action):
            return PlainDiff(
                at - base, Group.POLICY, "executed action", ChannelLayer.EXECUTED_ACTION
            )
    if len(rerun.steps) > len(original.steps):
        return PlainDiff(len(original.steps), Group.ENVIRONMENT, "rerun ran longer")
    return PlainDiff(None, None, "no difference")


# --- one capsule under one condition ------------------------------------------------------------


class CapsuleResult(BaseModel):
    capsule_id: str
    failure_mode: str | None
    seed: int
    initial_state_id: str | None
    a_hits: int
    b_hits: int
    attempts: int
    d_closed_loop: bool
    d_open_loop: bool | None
    d_diff_step: int | None
    d_diff_group: str | None
    d_diff_what: str
    e_closed_loop: bool
    e_open_loop: bool | None
    e_first_layer: str | None
    e_first_step: int | None
    e_confirmed_layer: str | None
    e_confirmed_step: int | None
    e_confirmed_group: str | None
    e_summary: str

    @property
    def explanation_scored(self) -> bool:
        return self.e_confirmed_group is not None

    @property
    def e_recovered(self) -> bool:
        return self.e_closed_loop or self.explanation_scored

    @property
    def d_recovered(self) -> bool:
        return self.d_closed_loop or (
            self.explanation_scored and self.d_diff_group == self.e_confirmed_group
        )


def _same(original: Trace, rerun: Trace) -> bool:
    return original.success == rerun.success and original.failure_mode == rerun.failure_mode


def _run(
    stack: Stack,
    spec: EpisodeSpec,
    control: RolloutControl,
    eval_id: str,
    judges: Sequence[FailureOracle] = (),
) -> Trace:
    recorder = TraceRecorder(judges)
    rollout(stack.env, stack.policy, spec, recorder, eval_id=eval_id, control=control)
    return recorder.trace


def evaluate_capsule(
    stack: Stack, capsule: LoadedCapsule, *, attempts: int, delays: Delays | None = None
) -> CapsuleResult:
    """Run arms A to E for one failure on the current setup."""
    manifest = capsule.manifest
    seed = manifest.episode.seed
    if seed is None:
        raise ValueError(f"capsule {capsule.capsule_id} has no seed")
    prepared = prepare(capsule, stack.oracles)
    judges = prepared.judges
    original = prepared.trace
    eval_id = manifest.source.eval_id

    def spec(suffix: str, *, initial_state: bool = True) -> EpisodeSpec:
        base = prepared.spec(suffix)
        if initial_state:
            return base
        return EpisodeSpec(
            episode_id=base.episode_id,
            seed=base.seed,
            initial_state_id=None,
            perturbation_point=base.perturbation_point,
            max_steps=base.max_steps,
        )

    def fresh(initial_state: bool) -> int:
        hits = 0
        for attempt in range(attempts):
            control = RolloutControl(
                policy_noise_seed=FRESH_NOISE_BASE + seed * 101 + attempt,
                arrival_delay=jitter(delays) if delays else None,
            )
            label = f"{'b' if initial_state else 'a'}-{attempt}"
            trace = _run(stack, spec(label, initial_state=initial_state), control, eval_id, judges)
            hits += _same(original, trace)
        return hits

    a_hits = fresh(initial_state=False)
    b_hits = fresh(initial_state=True)

    # C and D: the library's own generator, seeded as when the failure happened.
    # The careful team did not record when chunks arrived, so timing is fresh again.
    careful_control = RolloutControl(
        native_noise_seed=seed, arrival_delay=jitter(delays) if delays else None
    )
    careful = _run(stack, spec("d-rerun"), careful_control, eval_id, judges)
    diff = plain_diff(original, careful)

    # Open loop: D resets from the seed and sends the logged actions; E also restores the snapshot.
    actions = prepared.actions
    d_open = e_open = None
    if stack.env.capabilities().deterministic_physics:
        replay = RolloutControl(
            recipe=manifest.recipe,
            action=lambda i: actions[i] if i < len(actions) else None,
            use_policy=False,
        )
        d_open = _same(original, _run(stack, spec("d-replay"), replay, eval_id, judges))
        e_open = _same(
            original,
            _run(
                stack, prepared.spec("e-replay"), action_replay_control(prepared), eval_id, judges
            ),
        )

    diagnosis = diagnose(
        stack.env,
        stack.policy,
        capsule,
        mode=DiagnoseMode.POLICY_RERUN,
        oracles=stack.oracles,
    )
    report = diagnosis.report
    confirmed = report.confirmed if report.confirmation_method.value == "substitution" else None
    return CapsuleResult(
        capsule_id=capsule.capsule_id,
        failure_mode=manifest.outcome.failure_mode,
        seed=seed,
        initial_state_id=manifest.episode.initial_state_id,
        a_hits=a_hits,
        b_hits=b_hits,
        attempts=attempts,
        d_closed_loop=_same(original, careful),
        d_open_loop=d_open,
        d_diff_step=diff.step,
        d_diff_group=diff.group.value if diff.group else None,
        d_diff_what=diff.what,
        e_closed_loop=report.outcome_reproduced,
        e_open_loop=e_open,
        e_first_layer=report.first.layer.value if report.first and report.first.layer else None,
        e_first_step=report.first.step if report.first else None,
        e_confirmed_layer=confirmed.layer.value if confirmed and confirmed.layer else None,
        e_confirmed_step=confirmed.step if confirmed else None,
        e_confirmed_group=(
            LAYER_GROUP[confirmed.layer].value if confirmed and confirmed.layer else None
        ),
        e_summary=report.summary,
    )


# --- one condition -----------------------------------------------------------------------------


class Rate(BaseModel):
    hits: int
    trials: int
    rate: float
    ci95: tuple[float, float]

    @classmethod
    def of(cls, hits: int, trials: int) -> Rate:
        if trials == 0:
            return cls(hits=0, trials=0, rate=0.0, ci95=(0.0, 1.0))
        interval = wilson_interval(hits, trials)
        return cls(
            hits=hits,
            trials=trials,
            rate=hits / trials,
            ci95=(round(interval.low, 4), round(interval.high, 4)),
        )


class ConditionReport(BaseModel):
    faultline_version: str
    stack: str
    condition: str
    setup_changes: dict[str, list[str]]
    attempts: int
    a_seed: Rate
    b_seed_and_initial_state: Rate
    d_closed_loop: Rate
    d_open_loop: Rate
    e_closed_loop: Rate
    e_open_loop: Rate
    d_recovered: Rate
    e_recovered: Rate
    d_explained: int
    """Not reproduced, but explained. Reproduced failures are the closed-loop hits."""
    d_unexplained: int
    e_explained: int
    e_unexplained: int
    explanation_scored: int
    e_only_recovered: int
    d_only_recovered: int
    capsules: list[CapsuleResult]


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        items: Mapping[Any, Any] = value  # pyright: ignore[reportUnknownVariableType]
        for key, item in items.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    else:
        out[prefix] = value


EPISODE_FIELDS = frozenset({"env.env_seed", "env.initial_state_id"})
"""Identity fields that belong to one episode rather than to the setup."""


def setup_changes(stack: Stack, capsules: Sequence[LoadedCapsule]) -> dict[str, list[str]]:
    """Identity fields that differ between when the capsules were captured and now."""
    now: dict[str, Any] = {}
    _flatten("policy", stack.policy.identity().model_dump(mode="json"), now)
    _flatten("env", stack.env.identity().model_dump(mode="json"), now)
    changes: dict[str, set[str]] = {}
    for capsule in capsules:
        then: dict[str, Any] = {}
        _flatten("policy", capsule.manifest.policy.model_dump(mode="json"), then)
        _flatten("env", capsule.manifest.env.model_dump(mode="json"), then)
        for key in sorted({*then, *now}):
            if key in EPISODE_FIELDS:
                continue
            if then.get(key) != now.get(key):
                changes.setdefault(key, set()).add(f"{then.get(key)} -> {now.get(key)}")
    return {key: sorted(values) for key, values in sorted(changes.items())}


def run_condition(
    stack: Stack,
    store: CapsuleStore,
    capsule_ids: Sequence[str],
    *,
    condition: str,
    attempts: int = 3,
    delays: Delays | None = None,
    resume: bool = False,
    progress: Progress = _silent,
) -> ConditionReport:
    from pathlib import Path

    header: dict[str, JsonValue] = {
        "faultline_version": __version__,
        "stack": stack.name,
        "condition": condition,
        "attempts": attempts,
        "async_delays": list(delays) if delays else None,
        "capsules": [str(ref) for ref in capsule_ids],
    }
    journal = Journal(
        Path(store.root / "experiments" / f"drift-{stack.name}-{condition}.jsonl"),
        header,
        resume=resume,
    )
    capsules = [store.get(ref) for ref in capsule_ids]
    results: list[CapsuleResult] = []
    for done, capsule in enumerate(capsules, start=1):
        key = f"capsule/{capsule.capsule_id}"
        if key in journal:
            results.append(CapsuleResult.model_validate(journal[key]))
            continue
        started = time.monotonic()
        result = evaluate_capsule(stack, capsule, attempts=attempts, delays=delays)
        results.append(result)
        journal.record(key, result.model_dump(mode="json"))
        progress(
            f"[{condition}] capsule {done}/{len(capsules)}: "
            f"D {'yes' if result.d_closed_loop else 'no'}, "
            f"E {'yes' if result.e_closed_loop else 'no'}, "
            f"confirmed {result.e_confirmed_layer or '-'}, "
            f"diff {result.d_diff_group or '-'} ({time.monotonic() - started:.0f}s)"
        )
    n = len(results)
    open_d = [r.d_open_loop for r in results if r.d_open_loop is not None]
    open_e = [r.e_open_loop for r in results if r.e_open_loop is not None]
    return ConditionReport(
        faultline_version=__version__,
        stack=stack.name,
        condition=condition,
        setup_changes=setup_changes(stack, capsules),
        attempts=attempts,
        a_seed=Rate.of(sum(r.a_hits for r in results), n * attempts),
        b_seed_and_initial_state=Rate.of(sum(r.b_hits for r in results), n * attempts),
        d_closed_loop=Rate.of(sum(r.d_closed_loop for r in results), n),
        d_open_loop=Rate.of(sum(open_d), len(open_d)),
        e_closed_loop=Rate.of(sum(r.e_closed_loop for r in results), n),
        e_open_loop=Rate.of(sum(open_e), len(open_e)),
        d_recovered=Rate.of(sum(r.d_recovered for r in results), n),
        e_recovered=Rate.of(sum(r.e_recovered for r in results), n),
        d_explained=sum(r.d_recovered and not r.d_closed_loop for r in results),
        d_unexplained=sum(not r.d_recovered for r in results),
        e_explained=sum(r.e_recovered and not r.e_closed_loop for r in results),
        e_unexplained=sum(not r.e_recovered for r in results),
        explanation_scored=sum(r.explanation_scored for r in results),
        e_only_recovered=sum(r.e_recovered and not r.d_recovered for r in results),
        d_only_recovered=sum(r.d_recovered and not r.e_recovered for r in results),
        capsules=results,
    )


# --- planted bugs ------------------------------------------------------------------------------


class BugTrial(BaseModel):
    capsule_id: str
    e_layer: str | None
    e_step: int | None
    e_confirmed_layer: str | None
    e_correct: bool
    d_layer: str | None
    d_step: int | None
    d_what: str
    d_correct: bool


class BugResult(BaseModel):
    bug: str
    description: str
    expected_layers: list[str]
    applicable: bool
    reason: str = ""
    trials: list[BugTrial] = []
    e_named: bool = False
    d_named: bool = False


def evaluate_bug(
    load: Callable[[], Stack], capsules: Sequence[LoadedCapsule], name: str
) -> BugResult:
    """Plant bug ``name`` in a fresh stack and see who names its layer, per protocol.

    FaultLine's answer is the first diverging layer in its diagnosis; the careful team's is the
    first logged quantity that differs. A bug is named when at least 2 of 3 failures get it right
    (more generally, a strict majority).
    """
    from faultline.experiments.bugs import BY_NAME, BugNotApplicableError, plant

    bug = BY_NAME[name]
    expected = sorted(layer.value for layer in bug.layers)
    stack = load()
    try:
        try:
            bugged = plant(stack, name)
        except BugNotApplicableError as error:
            return BugResult(
                bug=name,
                description=bug.description,
                expected_layers=expected,
                applicable=False,
                reason=str(error),
            )
        trials: list[BugTrial] = []
        for capsule in capsules:
            seed = capsule.manifest.episode.seed
            prepared = prepare(capsule)
            report = diagnose(
                bugged.env,
                bugged.policy,
                capsule,
                mode=DiagnoseMode.POLICY_RERUN,
                oracles=bugged.oracles,
            ).report
            careful = _run(
                bugged,
                prepared.spec("bug-d"),
                RolloutControl(native_noise_seed=seed),
                capsule.manifest.source.eval_id,
            )
            diff = plain_diff(prepared.trace, careful)
            first = report.first.layer if report.first else None
            confirmed = report.confirmed.layer if report.confirmed else None
            trials.append(
                BugTrial(
                    capsule_id=capsule.capsule_id,
                    e_layer=first.value if first else None,
                    e_step=report.first.step if report.first else None,
                    e_confirmed_layer=confirmed.value if confirmed else None,
                    e_correct=first in bug.layers,
                    d_layer=diff.layer.value if diff.layer else None,
                    d_step=diff.step,
                    d_what=diff.what,
                    d_correct=diff.layer in bug.layers,
                )
            )
    finally:
        stack.close()
    majority = len(trials) // 2 + 1
    return BugResult(
        bug=name,
        description=bug.description,
        expected_layers=expected,
        applicable=True,
        trials=trials,
        e_named=sum(t.e_correct for t in trials) >= majority,
        d_named=sum(t.d_correct for t in trials) >= majority,
    )


class BugReport(BaseModel):
    faultline_version: str
    stack: str
    capsules: list[str]
    bugs: list[BugResult]
    applicable: int
    e_named: int
    d_named: int


def run_bugs(
    load: Callable[[], Stack],
    store: CapsuleStore,
    capsule_ids: Sequence[str],
    *,
    stack_name: str,
    names: Sequence[str] | None = None,
    per_bug: int = 3,
    resume: bool = False,
    progress: Progress = _silent,
) -> BugReport:
    from pathlib import Path

    from faultline.experiments.bugs import BUGS

    chosen = list(names) if names else [bug.name for bug in BUGS]
    selected = list(capsule_ids[:per_bug])
    listed: list[JsonValue] = list(selected)
    header: dict[str, JsonValue] = {
        "faultline_version": __version__,
        "stack": stack_name,
        "capsules": listed,
    }
    journal = Journal(
        Path(store.root / "experiments" / f"drift-{stack_name}-bugs.jsonl"), header, resume=resume
    )
    capsules = [store.get(ref) for ref in selected]
    results: list[BugResult] = []
    for name in chosen:
        key = f"bug/{name}"
        if key in journal:
            results.append(BugResult.model_validate(journal[key]))
            continue
        started = time.monotonic()
        result = evaluate_bug(load, capsules, name)
        results.append(result)
        journal.record(key, result.model_dump(mode="json"))
        verdict = (
            f"FaultLine {'yes' if result.e_named else 'no'}, diff {'yes' if result.d_named else 'no'}"
            if result.applicable
            else f"not applicable: {result.reason}"
        )
        progress(f"[bugs] {name}: {verdict} ({time.monotonic() - started:.0f}s)")
    applicable = [r for r in results if r.applicable]
    return BugReport(
        faultline_version=__version__,
        stack=stack_name,
        capsules=selected,
        bugs=results,
        applicable=len(applicable),
        e_named=sum(r.e_named for r in applicable),
        d_named=sum(r.d_named for r in applicable),
    )
