"""Diagnose a capsule: replay it, locate divergence, and confirm the cause by substitution.

Substitution (plan section 4.4): at the candidate step and layer, inject the original recorded
values from that point on and continue. If the original outcome reappears, that layer is
confirmed as the cause. Under action replay every upstream input already is the original, so an
environment-state divergence there is confirmed by construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from faultline.adapters import EnvAdapter, FailureOracle, Observation, PolicyAdapter
from faultline.divergence.locate import locate
from faultline.replay.engine import (
    PreparedCapsule,
    action_replay_control,
    captured_rerun_control,
    prepare,
)
from faultline.replay.evidence import (
    require_action_replay,
    require_captured_noise,
    require_policy_rerun,
    samples_noise,
)
from faultline.replay.reset_check import check_capsule_reset
from faultline.rollout import RolloutControl, rollout
from faultline.schema import (
    Calibration,
    ChannelLayer,
    ConfirmationMethod,
    DivergenceCandidate,
    DivergenceReport,
    ReproductionVerdict,
    VerificationMode,
)
from faultline.store.capsule import LoadedCapsule
from faultline.trace import Trace, TraceRecorder

SUBSTITUTABLE = {
    ChannelLayer.OBSERVATION,
    ChannelLayer.MODEL_INPUT,
    ChannelLayer.STOCHASTIC_INPUT,
    ChannelLayer.PREDICTED_ACTION,
    ChannelLayer.EXECUTED_ACTION,
}
STATE_LAYERS = {ChannelLayer.SCENE_STATE, ChannelLayer.ROBOT_OBJECT_STATE}


class DiagnoseMode(str, Enum):
    ACTION_REPLAY = "action_replay"
    POLICY_RERUN = "policy_rerun"


@dataclass(frozen=True)
class Diagnosis:
    report: DivergenceReport
    replay: Trace


def _run(
    env: EnvAdapter,
    policy: PolicyAdapter,
    prepared: PreparedCapsule,
    control: RolloutControl,
    suffix: str,
    max_steps: int | None = None,
) -> Trace:
    recorder = TraceRecorder(prepared.judges)
    rollout(
        env,
        policy,
        prepared.spec(suffix, max_steps=max_steps),
        recorder,
        eval_id=prepared.manifest.source.eval_id,
        control=control,
    )
    return recorder.trace


def _same_outcome(a: Trace, b: Trace) -> bool:
    return a.success == b.success and a.failure_mode == b.failure_mode


def _substituted(
    prepared: PreparedCapsule, base: RolloutControl, candidate: DivergenceCandidate
) -> RolloutControl | None:
    """``base`` with the candidate's layer replaced by original values from its step onward."""
    original = prepared.trace
    start = candidate.step
    layer = candidate.layer
    if layer in (ChannelLayer.OBSERVATION, ChannelLayer.MODEL_INPUT):
        base_o = original.steps[0].key.step if original.steps else 0
        chunk_at = {r.key.step - base_o: r.key.chunk_index for r in original.inference}

        def observation(step: int, current: Observation) -> Observation:
            chunk = chunk_at.get(step)
            if step < start or chunk is None:
                return current
            recorded = original.observations.get(chunk)
            if recorded is None:
                return current
            return Observation(arrays=recorded.arrays, instruction=current.instruction)

        return replace(base, observation=observation)
    if layer is ChannelLayer.STOCHASTIC_INPUT:
        chunks = [r.key.chunk_index for r in original.inference]
        first_chunk = chunks.index(original.steps[start].key.chunk_index)
        fallback = base.stochastic_input

        def noise(chunk: int) -> np.ndarray | None:
            captured = prepared.noise(chunk) if chunk >= first_chunk else None
            if captured is not None:
                return captured
            return fallback(chunk) if fallback else None

        return replace(base, stochastic_input=noise)
    if layer in (ChannelLayer.PREDICTED_ACTION, ChannelLayer.EXECUTED_ACTION):
        actions = prepared.actions

        def action(step: int) -> np.ndarray | None:
            return actions[step] if start <= step < len(actions) else None

        return replace(base, action=action)
    return None


def diagnose(
    env: EnvAdapter,
    policy: PolicyAdapter,
    capsule: LoadedCapsule,
    *,
    mode: DiagnoseMode = DiagnoseMode.POLICY_RERUN,
    calibration: Calibration | None = None,
    calibration_ref: str | None = None,
    tolerances: Mapping[str, float] | None = None,
    verification_mode: VerificationMode = VerificationMode.DEFAULT,
    max_substitutions: int = 8,
    check_reset: bool = False,
    oracles: Sequence[FailureOracle] = (),
) -> Diagnosis:
    """Replay ``capsule`` on the given stack and explain any divergence from the original.

    ``check_reset`` also checks the environment's own reset, which the replay does not use
    (ADR 0011). It closes and rebuilds the environment.
    """
    if mode is DiagnoseMode.ACTION_REPLAY:
        require_action_replay(capsule)
    else:
        require_policy_rerun(capsule)
        if samples_noise(policy):
            require_captured_noise(capsule)
    prepared = prepare(capsule, oracles)
    merged = {**(calibration.tolerances() if calibration else {}), **(tolerances or {})}
    if mode is DiagnoseMode.ACTION_REPLAY:
        base = action_replay_control(prepared)
        replayed = _run(env, policy, prepared, base, "diagnose-replay", len(prepared.actions))
    else:
        base = captured_rerun_control(prepared)
        replayed = _run(env, policy, prepared, base, "diagnose-rerun")

    original = prepared.trace
    candidates = locate(
        original,
        replayed,
        capsule.manifest.channels,
        merged,
        include_policy=mode is DiagnoseMode.POLICY_RERUN,
    )
    reproduced = _same_outcome(original, replayed)
    confirmed: DivergenceCandidate | None = None
    method = ConfirmationMethod.OBSERVED

    if candidates and not reproduced:
        if mode is DiagnoseMode.ACTION_REPLAY:
            confirmed = next((c for c in candidates if c.layer in STATE_LAYERS), candidates[0])
            method = ConfirmationMethod.SUBSTITUTION
        else:
            tried = 0
            for candidate in candidates:
                if candidate.layer not in SUBSTITUTABLE:
                    continue
                if tried >= max_substitutions:
                    break
                control = _substituted(prepared, base, candidate)
                if control is None:
                    continue
                tried += 1
                trial = _run(env, policy, prepared, control, f"substitute-{candidate.channel}")
                if _same_outcome(original, trial):
                    confirmed, method = candidate, ConfirmationMethod.SUBSTITUTION
                    break

    if reproduced:
        verdict = ReproductionVerdict.REPRODUCED
    elif confirmed is not None and method is ConfirmationMethod.SUBSTITUTION:
        verdict = ReproductionVerdict.EXPLAINED
    else:
        verdict = ReproductionVerdict.UNEXPLAINED
    report = DivergenceReport(
        capsule_id=capsule.capsule_id,
        attempt_kind=mode.value,
        calibration_ref=calibration_ref,
        verification_mode=verification_mode.value,
        diverged=bool(candidates),
        outcome_reproduced=reproduced,
        first=candidates[0] if candidates else None,
        confirmed=confirmed,
        confirmation_method=method,
        candidates=tuple(candidates),
        verdict=verdict,
        reset=check_capsule_reset(env, capsule) if check_reset else None,
        summary=_summary(candidates, reproduced, confirmed, method),
    )
    return Diagnosis(report=report, replay=replayed)


def _describe(c: DivergenceCandidate) -> str:
    layer = c.layer.value if c.layer else "unknown layer"
    return (
        f"{c.channel} ({layer}) at step {c.step}, error {c.error:.3g} > tolerance {c.tolerance:g}"
    )


def _summary(
    candidates: list[DivergenceCandidate],
    reproduced: bool,
    confirmed: DivergenceCandidate | None,
    method: ConfirmationMethod,
) -> str:
    if not candidates:
        return "Reproduction is faithful: every channel stayed within tolerance."
    first = f"First divergence: {_describe(candidates[0])}."
    if reproduced:
        return f"{first} The outcome was still reproduced, so this divergence did not matter."
    if confirmed is None:
        return f"{first} The outcome changed; no substitution restored it, so the cause is unconfirmed."
    how = "confirmed by substitution" if method is ConfirmationMethod.SUBSTITUTION else "observed"
    return f"{first} Cause: {_describe(confirmed)}, {how}."
