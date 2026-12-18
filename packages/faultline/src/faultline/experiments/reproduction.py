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
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field

from faultline import __version__
from faultline.adapters import EpisodeSpec
from faultline.campaign import episode_specs, sample_points
from faultline.capture import CaptureSession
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
)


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


def _campaign(
    stack: Stack,
    store: CapsuleStore,
    specs: Sequence[EpisodeSpec],
    *,
    pool: str,
    eval_id: str,
) -> tuple[int, list[LoadedCapsule]]:
    session = CaptureSession(
        stack.env,
        stack.policy,
        stack.oracles,
        store=store,
        failure_source=pool,
        stack_name=stack.name,
    )
    for spec in specs:
        rollout(stack.env, stack.policy, spec, session, eval_id=eval_id)
    failures = [r.capsule for r in session.results if not r.success and r.capsule is not None]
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
) -> PoolReport:
    outcomes: list[CapsuleOutcome] = []
    for capsule in capsules[:limit]:
        replay = action_replay(stack.env, stack.policy, capsule)
        exact = policy_rerun(stack.env, stack.policy, capsule)
        seed_only = policy_rerun(
            stack.env,
            stack.policy,
            capsule,
            attempts=attempts,
            captured_noise=False,
            seed_only=True,
        )
        fresh = policy_rerun(
            stack.env,
            stack.policy,
            capsule,
            attempts=attempts,
            captured_noise=False,
            reference_rate=reference_rate,
        )
        for result in (replay.result, exact.result, seed_only.result, fresh.result):
            store.record_attempt(result)
        point = capsule.manifest.perturbation_point
        outcomes.append(
            CapsuleOutcome(
                capsule_id=capsule.capsule_id,
                failure_mode=capsule.manifest.outcome.failure_mode,
                perturbation=dict(point.values) if point else {},
                action_replay_level=replay.result.level,
                captured_rerun_level=exact.result.level,
                seed_only_hits=seed_only.result.failure_mode_reproductions,
                fresh_noise_hits=fresh.result.failure_mode_reproductions,
                attempts=attempts,
                fresh_noise_level=fresh.result.level,
            )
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
) -> ReproductionReport:
    clean_specs = episode_specs(
        count=clean_episodes,
        base_seed=seed,
        max_steps=stack.max_steps,
        initial_state_ids=list(stack.initial_state_ids),
        prefix="clean",
    )
    clean_total, clean_failures = _campaign(
        stack, store, clean_specs, pool="evaluation", eval_id=f"headline-{seed}-clean"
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
            stack, store, specs, pool="discovery", eval_id=f"headline-{seed}-discovery"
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
