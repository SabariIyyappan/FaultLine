"""The single rollout loop shared by capture, replay, rerun, and divergence substitution.

FaultLine does not own evaluation for stacks that have a runner (plan section 10). This loop is
the minimal reference loop for stacks without one, and the engine behind replay: every replay mode
is the same loop with different overrides, so replay can never drift from capture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from faultline.adapters import (
    Array,
    EnvAdapter,
    EpisodeContext,
    EpisodeSpec,
    Observation,
    PolicyAdapter,
    RolloutObserver,
    Snapshot,
)
from faultline.schema import ConstructionRecipe, EpisodeInfo, JoinKey

POLICY_NOISE_STREAM = 1
"""Sub-stream index used to derive the policy's noise generator from the episode seed."""


@dataclass(frozen=True)
class RolloutControl:
    """Optional overrides applied during a rollout. ``None`` means "behave normally"."""

    recipe: ConstructionRecipe | None = None
    """Rebuild from this recipe instead of deriving one from the episode's perturbation point."""
    initial_snapshot: Snapshot | None = None
    """Restore this dynamic state after reset instead of using the reset state."""
    stochastic_input: Callable[[int], Array | None] | None = None
    """``chunk_index -> stochastic input`` to use verbatim instead of sampling fresh noise."""
    action: Callable[[int], Array | None] | None = None
    """``step -> action`` to execute instead of the policy's action (action replay)."""
    observation: Callable[[int, Observation], Observation] | None = None
    """``(step, observation) -> observation`` fed to the policy (observation substitution)."""
    perturbation_draws: Callable[[int], Array | None] | None = None
    """``step -> draws`` passed to the environment for per-step perturbations."""
    use_policy: bool = True
    """If False and ``action`` covers every step, the policy is never called."""
    policy_noise_seed: int | None = None
    """Seed for fresh policy noise; defaults to the episode seed. Lets a rerun keep the
    environment seed while drawing different policy noise."""
    native_noise_seed: int | None = None
    """Seed the policy's own generator instead (:class:`NativeRandomness`), and let it draw noise
    itself wherever ``stochastic_input`` supplies none."""


@dataclass(frozen=True)
class RolloutResult:
    episode_id: str
    success: bool
    termination_reason: str
    steps: int


def rollout(
    env: EnvAdapter,
    policy: PolicyAdapter,
    spec: EpisodeSpec,
    observer: RolloutObserver,
    *,
    eval_id: str,
    control: RolloutControl | None = None,
) -> RolloutResult:
    """Run one episode, reporting every inference and step to ``observer``."""
    control = control or RolloutControl()
    recipe = control.recipe or env.recipe(spec.perturbation_point)
    env.build(recipe)
    policy.reset()
    native = control.native_noise_seed is not None
    if native:
        # getattr rather than isinstance, so wrappers that delegate attributes also qualify.
        seed_native = getattr(policy, "seed_native", None)
        if not callable(seed_native):
            raise TypeError("the policy adapter cannot seed its own generator (seed_native)")
        seed_native(int(control.native_noise_seed or 0))
    observation = env.reset(spec.seed, spec.initial_state_id)
    if control.initial_snapshot is not None:
        observation = env.restore(control.initial_snapshot)
    snapshot = env.snapshot() if env.capabilities().snapshot_restore else None
    observer.on_episode_start(
        EpisodeContext(
            eval_id=eval_id,
            episode_id=spec.episode_id,
            episode=EpisodeInfo(
                seed=spec.seed,
                max_steps=spec.max_steps,
                initial_state_id=spec.initial_state_id,
            ),
            recipe=recipe,
            initial_observation=observation,
            initial_snapshot=snapshot,
            perturbation_point=spec.perturbation_point,
        )
    )

    chunk = policy.identity().action_chunk
    noise_seed = spec.seed if control.policy_noise_seed is None else control.policy_noise_seed
    noise_rng = np.random.default_rng([noise_seed, POLICY_NOISE_STREAM])
    step = seq = chunk_index = 0
    success, reason = False, "timeout"
    done = False
    while step < spec.max_steps and not done:
        policy_obs = control.observation(step, observation) if control.observation else observation
        n_actions = chunk.n_action_steps if chunk else 1
        actions: Array | None = None
        if control.use_policy:
            supplied = control.stochastic_input(chunk_index) if control.stochastic_input else None
            if supplied is not None or native:
                noise = supplied
            else:
                noise = policy.sample_stochastic_input(noise_rng)
            output = policy.infer(policy_obs, noise)
            key = JoinKey(
                eval_id=eval_id,
                episode_id=spec.episode_id,
                step=step,
                chunk_index=chunk_index,
                seq=seq,
            )
            observer.on_inference(key, policy_obs, output)
            seq += 1
            actions = output.action_chunk
            n_actions = min(n_actions, len(actions))

        for offset in range(n_actions):
            forced = control.action(step) if control.action else None
            if forced is not None:
                action = np.asarray(forced, dtype=np.float64)
            elif actions is not None:
                action = np.asarray(actions[offset], dtype=np.float64)
            else:
                raise ValueError(f"no action available at step {step}: policy disabled")
            draws = control.perturbation_draws(step) if control.perturbation_draws else None
            output_step = env.step(action, draws)
            key = JoinKey(
                eval_id=eval_id,
                episode_id=spec.episode_id,
                step=step,
                chunk_index=chunk_index,
                seq=seq,
            )
            observer.on_step(key, action, output_step)
            seq += 1
            step += 1
            observation = output_step.observation
            if output_step.done:
                done = True
                success = output_step.success
                raw_reason = output_step.info.get("termination")
                reason = "success" if success else str(raw_reason or "done")
                break
            if step >= spec.max_steps:
                break
        chunk_index += 1

    observer.on_episode_end(spec.episode_id, success, reason)
    return RolloutResult(
        episode_id=spec.episode_id, success=success, termination_reason=reason, steps=step
    )


class NullObserver:
    """Observer that ignores every event."""

    def on_episode_start(self, context: EpisodeContext) -> None:
        pass

    def on_inference(self, key: JoinKey, observation: Observation, output: object) -> None:
        pass

    def on_step(self, key: JoinKey, action: Array, output: object) -> None:
        pass

    def on_episode_end(self, episode_id: str, success: bool, termination_reason: str) -> None:
        pass
