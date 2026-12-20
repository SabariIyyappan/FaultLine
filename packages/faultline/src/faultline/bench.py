"""Measure capture overhead and capsule size (plan section 4.1)."""

from __future__ import annotations

import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faultline.adapters import Array, EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.recorder import Recorder
from faultline.rollout import POLICY_NOISE_STREAM, NullObserver, rollout
from faultline.stacks import Stack
from faultline.store.index import CAPSULES_DIR, CapsuleStore


@dataclass(frozen=True)
class CaptureBenchmark:
    episodes: int
    baseline_seconds: float
    capture_seconds: float
    mean_capsule_bytes: float

    @property
    def overhead(self) -> float:
        """Relative slowdown of capture versus an uninstrumented rollout, including writes."""
        return self.capture_seconds / self.baseline_seconds - 1.0


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _measure(
    specs: list[EpisodeSpec],
    plain: Callable[[EpisodeSpec], object],
    recorded: Callable[[EpisodeSpec], object],
) -> tuple[float, float]:
    """Total seconds of both variants, alternating so that slow drift affects them equally."""
    plain(specs[0])  # warm-up: model building and first-use caches
    seconds = [0.0, 0.0]
    for i, spec in enumerate(specs):
        for which in (0, 1) if i % 2 == 0 else (1, 0):
            start = time.perf_counter()
            (plain, recorded)[which](spec)
            seconds[which] += time.perf_counter() - start
    return seconds[0], seconds[1]


def _report(store: Path, episodes: int, seconds: tuple[float, float]) -> CaptureBenchmark:
    sizes = [_dir_size(p) for p in (store / CAPSULES_DIR).iterdir()]
    return CaptureBenchmark(
        episodes=episodes,
        baseline_seconds=seconds[0],
        capture_seconds=seconds[1],
        mean_capsule_bytes=sum(sizes) / max(len(sizes), 1),
    )


def benchmark_capture(stack: Stack, specs: list[EpisodeSpec]) -> CaptureBenchmark:
    """Run every episode uninstrumented and with capture of every episode persisted."""
    with tempfile.TemporaryDirectory() as tmp, CapsuleStore(Path(tmp)) as store:
        session = CaptureSession(
            describe_adapters(stack.env, stack.policy),
            stack.oracles,
            store=store,
            persist_all=True,
        )
        seconds = _measure(
            specs,
            lambda spec: rollout(
                stack.env, stack.policy, spec, NullObserver(), eval_id="bench-baseline"
            ),
            lambda spec: rollout(stack.env, stack.policy, spec, session, eval_id="bench-capture"),
        )
        return _report(Path(tmp), len(specs), seconds)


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


def benchmark_recorder(stack: Stack, specs: list[EpisodeSpec]) -> CaptureBenchmark:
    """Run a plain loop with and without a recorder that saves every episode."""
    with tempfile.TemporaryDirectory() as tmp:
        recorder = Recorder.for_stack(stack, tmp, persist_all=True, strict=True)
        seconds = _measure(
            specs,
            lambda spec: run_plain_loop(stack, spec),
            lambda spec: run_plain_loop(stack, spec, recorder),
        )
        return _report(Path(tmp), len(specs), seconds)
