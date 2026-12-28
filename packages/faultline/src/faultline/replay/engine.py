"""Action replay, policy rerun, and seed-only reruns of a capsule (plan sections 4.3 and 6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faultline.adapters import (
    EnvAdapter,
    EpisodeSpec,
    FailureOracle,
    OracleVerdict,
    PolicyAdapter,
)
from faultline.capabilities import cap_level
from faultline.capture.session import INITIAL, SNAPSHOTS
from faultline.replay.compare import Comparison, classify, compare_traces
from faultline.replay.evidence import (
    UnsupportedReplayError,
    capsule_oracle,
    require_action_replay,
    require_captured_noise,
    require_policy_rerun,
    samples_noise,
)
from faultline.rollout import RolloutControl, rollout
from faultline.schema import (
    AttemptKind,
    CapsuleManifest,
    ReproductionLevel,
    ReproductionResult,
    VerificationMode,
)
from faultline.stats import Interval, wilson_interval
from faultline.store.capsule import LoadedCapsule
from faultline.trace import Trace, TraceRecorder


@dataclass(frozen=True)
class PreparedCapsule:
    """Everything needed to re-create a captured episode."""

    capsule: LoadedCapsule
    trace: Trace
    snapshot: Mapping[str, NDArray[Any]] | None
    actions: list[NDArray[np.float64]]
    draws: list[NDArray[np.float64] | None]
    judges: tuple[FailureOracle, ...] = ()
    """The oracle that flagged the capsule, to judge its reruns the same way."""

    @property
    def manifest(self) -> CapsuleManifest:
        return self.capsule.manifest

    def spec(self, suffix: str, *, max_steps: int | None = None) -> EpisodeSpec:
        m = self.manifest
        return EpisodeSpec(
            episode_id=f"{m.source.episode_id}/{suffix}",
            # Only reached without a seed when a snapshot replaces the reset state.
            seed=m.episode.seed if m.episode.seed is not None else 0,
            initial_state_id=m.episode.initial_state_id,
            perturbation_point=m.perturbation_point,
            max_steps=max_steps if max_steps is not None else self.remaining_steps,
        )

    @property
    def remaining_steps(self) -> int:
        """Step budget left from the capsule's starting point."""
        episode = self.manifest.episode
        if episode.max_steps is None:
            raise UnsupportedReplayError("the capsule does not record its step budget (max_steps)")
        return episode.max_steps - episode.start_step

    def noise(self, index: int) -> NDArray[Any] | None:
        """Stochastic input of the ``index``-th captured inference.

        Chunk numbers in a capsule do not start at zero when a ring buffer trimmed it.
        """
        inference = self.trace.inference
        if index >= len(inference):
            return None
        return self.trace.stochastic.get(inference[index].key.chunk_index)

    def draw(self, index: int) -> NDArray[np.float64] | None:
        return self.draws[index] if index < len(self.draws) else None

    @property
    def arrival_delays(self) -> dict[int, int] | None:
        """Steps each chunk took to arrive, by order of request, if inference was async."""
        records = self.trace.inference
        if not any(r.arrival_delay_steps is not None for r in records):
            return None
        return {i: r.arrival_delay_steps or 0 for i, r in enumerate(records)}


def prepare(capsule: LoadedCapsule, oracles: Sequence[FailureOracle] = ()) -> PreparedCapsule:
    """Load the capsule. ``oracles`` are the stack's; without them only the ending is compared."""
    trace = Trace.from_capsule(capsule)
    judge = capsule_oracle(capsule, oracles)
    if judge is not None:
        mode = capsule.manifest.outcome.failure_mode
        trace.verdicts = (OracleVerdict(oracle=judge.name, failure_mode=mode),)
    snapshot = None
    if SNAPSHOTS in capsule.array_groups():
        prefix = f"{INITIAL}."
        snapshot = {
            name[len(prefix) :]: value
            for name, value in capsule.arrays(SNAPSHOTS).items()
            if name.startswith(prefix)
        }
    actions = [np.asarray(s.executed_action, dtype=np.float64) for s in trace.steps]
    draws = [
        np.asarray(s.perturbation_draws, dtype=np.float64) if s.perturbation_draws else None
        for s in trace.steps
    ]
    return PreparedCapsule(
        capsule=capsule,
        trace=trace,
        snapshot=snapshot,
        actions=actions,
        draws=draws,
        judges=(judge,) if judge is not None else (),
    )


def action_replay_control(prepared: PreparedCapsule) -> RolloutControl:
    """Restore the capsule's scene and feed back its recorded actions and draws."""
    actions = prepared.actions
    return RolloutControl(
        recipe=prepared.manifest.recipe,
        initial_snapshot=prepared.snapshot,
        action=lambda i: actions[i] if i < len(actions) else None,
        perturbation_draws=prepared.draw,
        use_policy=False,
    )


def captured_rerun_control(prepared: PreparedCapsule) -> RolloutControl:
    """Restore the capsule's scene and let the policy act with the captured stochastic input.

    Under async inference, each chunk also arrives after the captured delay.
    """
    delays = prepared.arrival_delays
    return RolloutControl(
        recipe=prepared.manifest.recipe,
        initial_snapshot=prepared.snapshot,
        stochastic_input=prepared.noise,
        perturbation_draws=prepared.draw,
        arrival_delay=(lambda i: delays.get(i, 0)) if delays is not None else None,
    )


@dataclass(frozen=True)
class ReplayOutcome:
    result: ReproductionResult
    comparison: Comparison
    trace: Trace


def action_replay(
    env: EnvAdapter,
    policy: PolicyAdapter,
    capsule: LoadedCapsule,
    *,
    tolerances: Mapping[str, float] | None = None,
    calibration_ref: str | None = None,
    verification_mode: VerificationMode = VerificationMode.DEFAULT,
    oracles: Sequence[FailureOracle] = (),
) -> ReplayOutcome:
    """Restore the captured scene and feed the recorded actions back into the environment.

    Tests whether the environment and its state were captured faithfully, independently of the
    policy.
    """
    require_action_replay(capsule)
    if not env.capabilities().snapshot_restore:
        raise UnsupportedReplayError(
            "action replay needs an environment adapter that can restore snapshots"
        )
    prepared = prepare(capsule, oracles)
    caps = capsule.manifest.capabilities

    recorder = TraceRecorder(prepared.judges)
    rollout(
        env,
        policy,
        prepared.spec("action-replay", max_steps=len(prepared.actions)),
        recorder,
        eval_id=capsule.manifest.source.eval_id,
        control=action_replay_control(prepared),
    )
    comparison = compare_traces(
        prepared.trace,
        recorder.trace,
        capsule.manifest.channels,
        tolerances=tolerances,
        include_policy=False,
    )
    level = cap_level(classify(comparison), caps)
    reproduced = int(comparison.outcome_match)
    mode_reproduced = int(comparison.outcome_match and comparison.failure_mode_match)
    result = ReproductionResult(
        capsule_id=capsule.capsule_id,
        kind=AttemptKind.ACTION_REPLAY,
        level=level,
        attempts=1,
        outcome_reproductions=reproduced,
        failure_mode_reproductions=mode_reproduced,
        tolerances={name: check.tolerance for name, check in comparison.env.items()},
        calibration_ref=calibration_ref,
        verification_mode=verification_mode,
    )
    return ReplayOutcome(result=result, comparison=comparison, trace=recorder.trace)


@dataclass(frozen=True)
class RerunOutcome:
    result: ReproductionResult
    reproduced: list[bool]
    """Per attempt: same outcome and same failure mode as the capsule."""
    interval: Interval
    """95% Wilson interval of the failure-mode reproduction rate."""
    comparisons: list[Comparison]


def policy_rerun(
    env: EnvAdapter,
    policy: PolicyAdapter,
    capsule: LoadedCapsule,
    *,
    attempts: int = 1,
    captured_noise: bool = True,
    seed_only: bool = False,
    reference_rate: float | None = None,
    base_noise_seed: int = 1_000_003,
    tolerances: Mapping[str, float] | None = None,
    calibration_ref: str | None = None,
    oracles: Sequence[FailureOracle] = (),
) -> RerunOutcome:
    """Let the policy act again on the captured condition.

    * ``captured_noise=True`` (one attempt): replays the captured stochastic input, testing exact
      reconstruction of the whole rollout including the policy.
    * ``captured_noise=False``: fresh policy noise per attempt, measuring how often the condition
      reproduces the failure. A statistical level is claimed only if the Wilson lower bound of the
      reproduction rate exceeds ``reference_rate`` (the clean failure rate of the task).
    * ``seed_only=True``: the baseline arm. Re-creates the episode from what a typical evaluation
      saves (environment seed, task, initial-state id, perturbation) without the capsule's
      snapshot, recorded perturbation draws, or policy noise.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    if seed_only and captured_noise:
        raise ValueError("seed-only reruns cannot use captured noise")
    require_policy_rerun(capsule, seed_only=seed_only)
    if captured_noise and samples_noise(policy):
        require_captured_noise(capsule)
    prepared = prepare(capsule, oracles)
    caps = capsule.manifest.capabilities

    reproduced: list[bool] = []
    comparisons: list[Comparison] = []
    for attempt in range(attempts):
        if seed_only:
            control = RolloutControl(policy_noise_seed=base_noise_seed + attempt)
        elif captured_noise:
            control = captured_rerun_control(prepared)
        else:
            control = replace(
                captured_rerun_control(prepared),
                stochastic_input=None,
                policy_noise_seed=base_noise_seed + attempt,
            )
        recorder = TraceRecorder(prepared.judges)
        rollout(
            env,
            policy,
            prepared.spec(f"{'seed-only' if seed_only else 'rerun'}-{attempt}"),
            recorder,
            eval_id=capsule.manifest.source.eval_id,
            control=control,
        )
        comparison = compare_traces(
            prepared.trace, recorder.trace, capsule.manifest.channels, tolerances=tolerances
        )
        comparisons.append(comparison)
        reproduced.append(comparison.outcome_match and comparison.failure_mode_match)

    hits = sum(reproduced)
    interval = wilson_interval(hits, attempts)
    if captured_noise and attempts == 1:
        level = classify(comparisons[0])
    elif reference_rate is not None and interval.low > reference_rate:
        level = ReproductionLevel.STATISTICAL_REPRODUCTION
    else:
        level = ReproductionLevel.NOT_REPRODUCED
    result = ReproductionResult(
        capsule_id=capsule.capsule_id,
        kind=AttemptKind.SEED_ONLY if seed_only else AttemptKind.POLICY_RERUN,
        level=cap_level(level, caps),
        attempts=attempts,
        outcome_reproductions=sum(c.outcome_match for c in comparisons),
        failure_mode_reproductions=hits,
        tolerances={n: c.tolerance for n, c in comparisons[0].env.items()},
        calibration_ref=calibration_ref,
        used_captured_stochastic_input=captured_noise,
        notes=(
            f"wilson95=[{interval.low:.3f}, {interval.high:.3f}]"
            + (f"; reference_rate={reference_rate}" if reference_rate is not None else "")
        ),
    )
    return RerunOutcome(
        result=result, reproduced=reproduced, interval=interval, comparisons=comparisons
    )
