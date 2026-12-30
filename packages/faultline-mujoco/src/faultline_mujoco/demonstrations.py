"""Demonstrations for the toy stack: its own successful runs, rendered again under a change.

Camera and light change the picture and not the physics, so repeating the recorded actions in the
changed scene gives the same motion with new images.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from faultline.adapters import DemoCopy
from faultline.schema import PerturbationPoint
from faultline_mujoco import __version__
from faultline_mujoco.env import ToyPushEnv
from faultline_mujoco.policy import N_ACTION_STEPS, ToyVisionPolicy

COUNT = 6
MAX_STEPS = 150


class ToyDemonstrations:
    source = "faultline-toy/successful-runs"
    revision: str | None = __version__

    def __init__(self) -> None:
        self._recorded: list[tuple[int, NDArray[np.float64]]] = []

    def count(self) -> int:
        return COUNT

    def write(self, copies: Sequence[DemoCopy], out_dir: Path) -> None:
        env = ToyPushEnv()
        recorded = self._record(env)
        for i, copy in enumerate(copies):
            seed, actions = recorded[copy.demo]
            env.build(env.recipe(PerturbationPoint(values=dict(copy.changes))))
            observation = env.reset(seed)
            images, positions = [], []
            for action in actions:
                images.append(observation.arrays["image"])
                positions.append(observation.arrays["pusher_pos"])
                observation = env.step(action).observation
            np.savez_compressed(
                out_dir / f"{i:04d}.npz",
                demo=copy.demo,
                images=np.stack(images),
                pusher_pos=np.stack(positions),
                actions=actions,
            )
        env.close()

    def _record(self, env: ToyPushEnv) -> list[tuple[int, NDArray[np.float64]]]:
        """Scene seed and actions of the first successful runs in the unchanged scene."""
        policy = ToyVisionPolicy()
        env.build(env.recipe(None))
        for seed in range(10 * COUNT):
            if len(self._recorded) == COUNT:
                break
            rng = np.random.default_rng(seed)
            observation, actions = env.reset(seed), []
            done = success = False
            while not done and len(actions) < MAX_STEPS:
                chunk = policy.infer(observation, policy.sample_stochastic_input(rng)).action_chunk
                for action in chunk[:N_ACTION_STEPS]:
                    output = env.step(action)
                    actions.append(np.asarray(action))
                    observation, done, success = output.observation, output.done, output.success
                    if done:
                        break
            if success:
                self._recorded.append((seed, np.stack(actions)))
        if len(self._recorded) < COUNT:
            raise RuntimeError("the toy policy did not succeed often enough to record")
        return self._recorded
