"""Decide whether a capsule holds the evidence an operation needs, and say what is missing.

A capsule recorded in someone else's test loop may lack a snapshot, a seed, or the policy's noise
(ADR 0008). Replaying it anyway would produce a result that looks like evidence but is not.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from faultline.adapters import FailureOracle, PolicyAdapter
from faultline.capabilities import supports_action_replay, supports_policy_rerun
from faultline.capture.session import SNAPSHOTS
from faultline.store.capsule import LoadedCapsule

HINT = (
    "Evidence that was not recorded cannot be added later; record new episodes with it. "
    "See https://github.com/SabariIyyappan/FaultLine/blob/main/docs/connect-your-stack.md"
)


class UnsupportedReplayError(RuntimeError):
    """The capsule's evidence or the stack's capabilities do not allow the operation."""


def capsule_oracle(
    capsule: LoadedCapsule, oracles: Sequence[FailureOracle]
) -> FailureOracle | None:
    """The oracle that flagged this failure, if it can also judge a rerun (ADR 0013).

    A trimmed recording starts partway through the episode, so what the oracle saw may lie before it.
    """
    outcome = capsule.manifest.outcome
    if outcome.success or capsule.manifest.episode.start_step != 0:
        return None
    return next((o for o in oracles if o.name == outcome.oracle), None)


def _refuse(operation: str, missing: list[str]) -> None:
    if missing:
        raise UnsupportedReplayError(
            f"{operation} is not possible for this capsule: {'; '.join(missing)}. {HINT}"
        )


def require_action_replay(capsule: LoadedCapsule) -> None:
    """Raise :class:`UnsupportedReplayError` unless the recorded actions can be replayed."""
    missing: list[str] = []
    if SNAPSHOTS not in capsule.array_groups():
        missing.append("no simulator snapshot was recorded")
    elif not supports_action_replay(capsule.manifest.capabilities):
        missing.append("its stack was not shown to restore snapshots (env.snapshot_restore)")
    if not capsule.steps():
        missing.append("no steps were recorded")
    _refuse("action replay", missing)


def require_policy_rerun(capsule: LoadedCapsule, *, seed_only: bool = False) -> None:
    """Raise :class:`UnsupportedReplayError` unless the policy can act again from the same start.

    Whether missing noise matters depends on the policy; see :func:`require_captured_noise`.
    """
    manifest = capsule.manifest
    episode = manifest.episode
    has_snapshot = SNAPSHOTS in capsule.array_groups() and not seed_only
    missing: list[str] = []
    if not seed_only and not supports_policy_rerun(manifest.capabilities):
        missing.append(
            "its starting scene cannot be re-created (no usable simulator snapshot, and no "
            "repeatable reset)"
        )
    if not has_snapshot:
        if episode.seed is None:
            missing.append("no environment seed was recorded")
        if episode.start_step != 0:
            missing.append(f"recording starts at step {episode.start_step}, without a snapshot")
    if episode.max_steps is None:
        missing.append("no step budget was recorded (max_steps)")
    steps, inference = capsule.steps(), capsule.inference()
    if not inference:
        missing.append("no inference was recorded")
    elif steps and steps[0].key.step < inference[0].key.step:
        count = inference[0].key.step - steps[0].key.step
        missing.append(
            f"{count} steps ran before the first inference, which policy reruns cannot repeat yet"
        )
    _refuse("seed-only rerun" if seed_only else "policy rerun", missing)


def samples_noise(policy: PolicyAdapter) -> bool:
    """Whether the policy takes a stochastic input at all."""
    return policy.sample_stochastic_input(np.random.default_rng(0)) is not None


def require_captured_noise(capsule: LoadedCapsule) -> None:
    """Raise unless every inference of a stochastic policy recorded its noise."""
    inference = capsule.inference()
    without = sum(record.stochastic_input_ref is None for record in inference)
    if without:
        raise UnsupportedReplayError(
            f"the policy noise was not recorded for {without} of {len(inference)} inferences, so "
            "the rollout cannot be rerun exactly. Use fresh noise (--fresh-noise) to measure how "
            f"often the failure happens instead. {HINT}"
        )
