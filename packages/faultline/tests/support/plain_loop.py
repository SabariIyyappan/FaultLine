"""An ordinary test loop, to check that recording one gives what FaultLine's own loop gives."""

from __future__ import annotations

from collections import deque

import numpy as np

from faultline.adapters import Array, EpisodeSpec
from faultline.recorder import Recorder
from faultline.rollout import POLICY_NOISE_STREAM
from faultline.stacks import Stack


def run_plain_loop(stack: Stack, spec: EpisodeSpec, recorder: Recorder | None = None) -> bool:
    """An ordinary test loop like one a team already has, optionally with a recorder in it."""
    env, policy = stack.env, stack.policy
    env.build(env.recipe(spec.perturbation_point))
    policy.reset()
    observation = env.reset(spec.seed, spec.initial_state_id)
    config = policy.identity().action_chunk
    per_chunk = config.n_action_steps if config else 1
    rng = np.random.default_rng([spec.seed, POLICY_NOISE_STREAM])
    episode = (
        recorder.episode(
            observation=observation,
            seed=spec.seed,
            initial_state_id=spec.initial_state_id,
            max_steps=spec.max_steps,
            episode_id=spec.episode_id,
            perturbation_point=spec.perturbation_point,
            snapshot=env.snapshot if env.capabilities().snapshot_restore else None,
        )
        if recorder
        else None
    )
    plan: deque[Array] = deque()
    done = success = False
    reason: str | None = None
    for _ in range(spec.max_steps):
        if not plan:
            noise = policy.sample_stochastic_input(rng)
            output = policy.infer(observation, noise)
            if episode:
                episode.inference(
                    observation, output.action_chunk, noise=noise, channels=output.channels
                )
            plan.extend(output.action_chunk[:per_chunk])
        action = plan.popleft()
        result = env.step(action)
        observation, done, success = result.observation, result.done, result.success
        if episode:
            episode.step(
                action,
                observation,
                reward=result.reward,
                done=done,
                channels=result.channels,
                perturbation_draws=result.perturbation_draws,
            )
        if done:
            raw = result.info.get("termination")
            reason = None if raw is None else str(raw)
            break
    if episode:
        episode.end(success, reason)
    return success
