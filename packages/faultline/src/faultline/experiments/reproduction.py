"""Headline experiment: capsule reproduction versus seed-only reproduction (plan section 22).

Protocol:

* Two failure pools, reported separately: failures from clean evaluation, and failures from a
  random perturbation sweep ("discovery"). Search finds boundary conditions that are inherently
  close to 50/50, which would otherwise exaggerate how badly seeds reproduce failures.
* "Reproduced" means the same outcome *and* the same failure mode.
* The clean failure rate of the task, measured in the clean pool, is the reference rate for
  statistical claims.
* For each failure: action replay, a captured-noise policy rerun, ``attempts`` seed-only reruns,
  and ``attempts`` fresh-noise reruns from the capsule.
* Seed-only means what a typical evaluation saves: environment seed, task, initial-state id, and
  perturbation, without the policy's noise, the scene snapshot, or perturbation draws.
* Every failure gets its own policy noise seeds. Its seed-only and fresh-noise reruns share them, so
  the two arms are paired: any difference between them comes from what the capsule restores.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
from pydantic import BaseModel, Field, JsonValue

from faultline import __version__
from faultline.adapters import EpisodeSpec
from faultline.campaign import episode_specs, sample_points
from faultline.capture import CaptureSession, describe_adapters
from faultline.experiments.journal import Journal
from faultline.ids import content_id
from faultline.replay import action_replay, policy_rerun
from faultline.rollout import rollout
from faultline.schema import ReproductionLevel
from faultline.stacks import Stack
from faultline.stats import wilson_interval
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore

ASSUMPTIONS = (
    "Seed-only reruns restore the environment seed, task, initial-state id, and perturbation, but "
    "not the policy's stochastic input, the scene snapshot, or per-step perturbation draws.",
    "Reproduced means the same outcome and the same failure mode (termination reason).",
    "The reference failure rate is the failure fraction of the clean pool's campaign.",
    "Each failure has its own policy noise seeds, shared by its seed-only and fresh-noise reruns: "
    "the two arms are paired, not independent evidence.",
)

_NOISE_SEED_STREAM = 1_000_003


Progress = Callable[[str], None]


def _silent(message: str) -> None:
    """Default progress sink."""


def _noise_seed(episode_seed: int) -> int:
    """First policy noise seed for a failure's reruns; attempts count up from it.

    Derived from the episode seed, which is unique within a run, so that repeating the experiment
    repeats the noise. Capsule ids would not work: they include the capture time.
    """
    return int(np.random.SeedSequence([_NOISE_SEED_STREAM, episode_seed]).generate_state(1)[0])


class _Pace:
    """Estimates the time left from the rollouts finished so far in this process."""

    def __init__(self, remaining: int) -> None:
        self.remaining = remaining
        self._rollouts = 0
        self._seconds = 0.0

    def skip(self, rollouts: int) -> None:
        self.remaining -= rollouts

    def finish(self, rollouts: int, seconds: float) -> str:
        self.remaining -= rollouts
        self._rollouts += rollouts
        self._seconds += seconds
        hours = self.remaining * self._seconds / self._rollouts / 3600
        return f"{seconds:.0f}s, at most {hours:.1f}h left"


class Rate(BaseModel):
    hits: int
    trials: int
    rate: float
    ci95: tuple[float, float]

    @classmethod
    def of(cls, hits: int, trials: int) -> Rate:
        interval = wilson_interval(hits, trials)
        return cls(
            hits=hits,
            trials=trials,
            rate=hits / trials if trials else 0.0,
            ci95=(round(interval.low, 4), round(interval.high, 4)),
        )


class CapsuleOutcome(BaseModel):
    capsule_id: str
    failure_mode: str | None
    perturbation: dict[str, float | int | str]
    action_replay_level: ReproductionLevel
    captured_rerun_level: ReproductionLevel
    seed_only_hits: int
    fresh_noise_hits: int
    attempts: int
    noise_seed: int = Field(description="Policy noise seed of attempt 0; later attempts add 1.")
    seed_only_reproduced: list[bool] = Field(description="Per attempt, in noise-seed order.")
    fresh_noise_reproduced: list[bool] = Field(description="Per attempt, in noise-seed order.")
    fresh_noise_level: ReproductionLevel


class PoolReport(BaseModel):
    pool: str
    episodes: int
    failures: int
    evaluated: int
    action_replay_exact: Rate
    capsule_reproduction: Rate = Field(description="Captured-noise rerun reproduced the failure.")
    seed_only_reproduction: Rate = Field(description="Pooled over all seed-only attempts.")
    fresh_noise_reproduction: Rate = Field(description="Pooled over all fresh-noise attempts.")
    statistically_confirmed: int
    capsules: list[CapsuleOutcome]


class ReproductionReport(BaseModel):
    faultline_version: str
    stack: str
    seed: int
    attempts: int
    reference_failure_rate: float
    assumptions: tuple[str, ...] = ASSUMPTIONS
    pools: list[PoolReport]


def _rollouts_per_capsule(attempts: int) -> int:
    return 2 + 2 * attempts  # action replay, captured noise, seed-only, fresh noise


def _campaign(
    stack: Stack,
    store: CapsuleStore,
    specs: Sequence[EpisodeSpec],
    *,
    pool: str,
    eval_id: str,
    journal: Journal,
    progress: Progress,
    pace: _Pace,
) -> tuple[int, list[LoadedCapsule]]:
    session = CaptureSession(
        describe_adapters(stack.env, stack.policy),
        stack.oracles,
        store=store,
        failure_source=pool,
        stack_name=stack.name,
    )
    failures: list[LoadedCapsule] = []
    for done, spec in enumerate(specs, start=1):
        key = f"episode/{spec.episode_id}"
        if key in journal:
            capsule_id = journal[key]
            if capsule_id is not None:
                failures.append(store.get(str(capsule_id)))
            pace.skip(1)
            continue
        started = time.monotonic()
        rollout(stack.env, stack.policy, spec, session, eval_id=eval_id)
        result = session.results[-1]
        capsule = None if result.success else result.capsule
        if capsule is not None:
            failures.append(capsule)
        journal.record(key, capsule.capsule_id if capsule is not None else None)
        progress(
            f"[{pool}] episode {done}/{len(specs)}: {'success' if result.success else 'failure'}"
            f" ({len(failures)} failures so far, {pace.finish(1, time.monotonic() - started)})"
        )
    return len(specs), failures


def _evaluate(
    stack: Stack,
    store: CapsuleStore,
    pool: str,
    episodes: int,
    capsules: Sequence[LoadedCapsule],
    *,
    attempts: int,
    reference_rate: float,
    limit: int,
    journal: Journal,
    progress: Progress,
    pace: _Pace,
) -> PoolReport:
    outcomes: list[CapsuleOutcome] = []
    selected = capsules[:limit]
    rollouts = _rollouts_per_capsule(attempts)
    for done, capsule in enumerate(selected, start=1):
        key = f"capsule/{pool}/{capsule.capsule_id}"
        if key in journal:
            outcomes.append(CapsuleOutcome.model_validate(journal[key]))
            pace.skip(rollouts)
            continue
        started = time.monotonic()
        replay = action_replay(stack.env, stack.policy, capsule, oracles=stack.oracles)
        exact = policy_rerun(stack.env, stack.policy, capsule, oracles=stack.oracles)
        episode_seed = capsule.manifest.episode.seed
        if episode_seed is None:  # impossible for capsules this experiment captured itself
            raise ValueError(f"capsule {capsule.capsule_id} has no seed for the seed-only arm")
        noise_seed = _noise_seed(episode_seed)
        seed_only = policy_rerun(
            stack.env,
            stack.policy,
            capsule,
            attempts=attempts,
            captured_noise=False,
            seed_only=True,
            base_noise_seed=noise_seed,
            oracles=stack.oracles,
        )
        fresh = policy_rerun(
            stack.env,
            stack.policy,
            capsule,
            attempts=attempts,
            captured_noise=False,
            reference_rate=reference_rate,
            base_noise_seed=noise_seed,
            oracles=stack.oracles,
        )
        for result in (replay.result, exact.result, seed_only.result, fresh.result):
            store.record_attempt(result)
        point = capsule.manifest.perturbation_point
        outcome = CapsuleOutcome(
            capsule_id=capsule.capsule_id,
            failure_mode=capsule.manifest.outcome.failure_mode,
            perturbation=dict(point.values) if point else {},
            action_replay_level=replay.result.level,
            captured_rerun_level=exact.result.level,
            seed_only_hits=seed_only.result.failure_mode_reproductions,
            fresh_noise_hits=fresh.result.failure_mode_reproductions,
            attempts=attempts,
            noise_seed=noise_seed,
            seed_only_reproduced=seed_only.reproduced,
            fresh_noise_reproduced=fresh.reproduced,
            fresh_noise_level=fresh.result.level,
        )
        outcomes.append(outcome)
        journal.record(key, outcome.model_dump(mode="json"))
        progress(
            f"[{pool}] capsule {done}/{len(selected)}: replay {outcome.action_replay_level.value},"
            f" seed-only {outcome.seed_only_hits}/{attempts},"
            f" fresh noise {outcome.fresh_noise_hits}/{attempts}"
            f" ({pace.finish(rollouts, time.monotonic() - started)})"
        )
    exact_level = ReproductionLevel.EXACT_EXECUTION_REPLAY
    n = len(outcomes)
    return PoolReport(
        pool=pool,
        episodes=episodes,
        failures=len(capsules),
        evaluated=n,
        action_replay_exact=Rate.of(sum(o.action_replay_level is exact_level for o in outcomes), n),
        capsule_reproduction=Rate.of(
            sum(o.captured_rerun_level is not ReproductionLevel.NOT_REPRODUCED for o in outcomes), n
        ),
        seed_only_reproduction=Rate.of(sum(o.seed_only_hits for o in outcomes), n * attempts),
        fresh_noise_reproduction=Rate.of(sum(o.fresh_noise_hits for o in outcomes), n * attempts),
        statistically_confirmed=sum(
            o.fresh_noise_level is ReproductionLevel.STATISTICAL_REPRODUCTION for o in outcomes
        ),
        capsules=outcomes,
    )


def run_reproduction_experiment(
    stack: Stack,
    store: CapsuleStore,
    *,
    clean_episodes: int = 100,
    discovery_episodes: int = 100,
    attempts: int = 10,
    max_capsules_per_pool: int = 20,
    seed: int = 0,
    resume: bool = False,
    progress: Progress = _silent,
) -> ReproductionReport:
    """Run the protocol. With ``resume``, skip work an interrupted run with the same settings,
    stack, and store already finished; work that was cut short runs again."""
    header: dict[str, JsonValue] = {
        "faultline_version": __version__,
        "stack": stack.name,
        "policy": content_id(stack.policy.identity()),
        "environment": content_id(stack.env.recipe(None)),
        "max_steps": stack.max_steps,
        "clean_episodes": clean_episodes,
        "discovery_episodes": discovery_episodes,
        "attempts": attempts,
        "max_capsules_per_pool": max_capsules_per_pool,
        "seed": seed,
        "noise_seeds": "per-failure",  # refuses to resume runs that shared seeds across failures
    }
    journal = Journal(
        store.root / "experiments" / f"reproduction-{stack.name}-seed{seed}.jsonl",
        header,
        resume=resume,
    )
    if len(journal):
        progress(f"resuming: {len(journal)} finished steps found in {journal.path}")
    has_discovery = stack.env.perturbation_space() is not None and discovery_episodes > 0
    # An upper bound until the failures are known: every pool fills its capsule limit.
    per_capsule = _rollouts_per_capsule(attempts)
    pace = _Pace(
        clean_episodes
        + min(clean_episodes, max_capsules_per_pool) * per_capsule
        + (discovery_episodes + min(discovery_episodes, max_capsules_per_pool) * per_capsule)
        * has_discovery
    )
    clean_specs = episode_specs(
        count=clean_episodes,
        base_seed=seed,
        max_steps=stack.max_steps,
        initial_state_ids=list(stack.initial_state_ids),
        prefix="clean",
    )
    clean_total, clean_failures = _campaign(
        stack,
        store,
        clean_specs,
        pool="evaluation",
        eval_id=f"headline-{seed}-clean",
        journal=journal,
        progress=progress,
        pace=pace,
    )
    reference_rate = len(clean_failures) / clean_total

    space = stack.env.perturbation_space()
    discovery_failures: list[LoadedCapsule] = []
    discovery_total = 0
    if space is not None and discovery_episodes:
        points = sample_points(space, discovery_episodes, np.random.default_rng([seed, 42]))
        specs = [
            EpisodeSpec(
                episode_id=f"discovery-{i:05d}",
                seed=seed + 100_000 + i,
                initial_state_id=(
                    stack.initial_state_ids[i % len(stack.initial_state_ids)]
                    if stack.initial_state_ids
                    else None
                ),
                perturbation_point=point,
                max_steps=stack.max_steps,
            )
            for i, point in enumerate(points)
        ]
        discovery_total, discovery_failures = _campaign(
            stack,
            store,
            specs,
            pool="discovery",
            eval_id=f"headline-{seed}-discovery",
            journal=journal,
            progress=progress,
            pace=pace,
        )

    pace.remaining = per_capsule * sum(
        min(len(failures), max_capsules_per_pool)
        for failures in (clean_failures, discovery_failures)
    )
    pools = [
        _evaluate(
            stack,
            store,
            "evaluation",
            clean_total,
            clean_failures,
            attempts=attempts,
            reference_rate=reference_rate,
            limit=max_capsules_per_pool,
            journal=journal,
            progress=progress,
            pace=pace,
        ),
        _evaluate(
            stack,
            store,
            "discovery",
            discovery_total,
            discovery_failures,
            attempts=attempts,
            reference_rate=reference_rate,
            limit=max_capsules_per_pool,
            journal=journal,
            progress=progress,
            pace=pace,
        ),
    ]
    return ReproductionReport(
        faultline_version=__version__,
        stack=stack.name,
        seed=seed,
        attempts=attempts,
        reference_failure_rate=reference_rate,
        pools=pools,
    )
