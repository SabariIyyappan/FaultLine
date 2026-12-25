"""Environment adapter: gym-pusht (`gym_pusht/PushT-v0`) for FaultLine."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np

from faultline.adapters import Array, Observation, Snapshot, StepOutput
from faultline.schema import (
    ChannelLayer,
    ChannelSpec,
    ConstructionRecipe,
    EnvCapabilities,
    EnvIdentity,
    PerturbationPoint,
    PerturbationSpace,
)
from faultline_pusht import MAX_STEPS, N_OBS_STEPS, __version__
from faultline_pusht.perturbations import NOMINAL, PERTURBATION_SPACE, perturb_image

BUILDER = "pusht/gym-pusht"
LIBRARIES = (
    "gym-pusht",
    "gymnasium",
    "pymunk",
    "pygame",
    "opencv-python",
    "opencv-python-headless",
    "numpy",
)


def _versions() -> dict[str, str]:
    found = {"faultline-pusht": __version__}
    for name in LIBRARIES:
        with suppress(PackageNotFoundError):  # OpenCV ships under more than one name
            found[name] = version(name)
    return found


class PushtEnv:
    def __init__(self) -> None:
        self._env: Any = None
        self._params: dict[str, Any] | None = None
        self._visual: dict[str, Any] = {}
        self._seed = 0
        self._actions: list[Array] = []
        # The policy looks at the last N_OBS_STEPS observations, but is only called once per chunk,
        # so the environment side keeps them.
        self._history: deque[dict[str, Array]] = deque(maxlen=N_OBS_STEPS)

    # ------------------------------------------------------------------ what is this environment?
    def identity(self) -> EnvIdentity:
        return EnvIdentity(
            benchmark="gym_pusht", task="PushT-v0", versions=_versions(), env_seed=self._seed
        )

    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(
            snapshot_restore=True,  # by repeating the actions since the reset; see `snapshot`
            restageable_initial_condition=True,
            deterministic_physics=True,
        )

    def channels(self) -> Sequence[ChannelSpec]:
        """Physics is float64 on the CPU and repeats bit for bit. Coverage can differ by about 1e-16,
        because gym-pusht adds up the block's shapes in set order. "Exact" stays at 1e-9.

        The looser limits are judgement calls: 2 px of a 512 px board, 0.02 rad, 1% coverage.
        """

        def spec(name: str, order: int, units: str, loose: float | None) -> ChannelSpec:
            return ChannelSpec(
                name=name,
                order=order,
                side="env",
                layer=ChannelLayer.ROBOT_OBJECT_STATE,
                units=units,
                default_tolerance=1e-9,
                trajectory_tolerance=loose,
            )

        return [
            spec("agent_position", 0, "px", 2.0),
            spec("agent_velocity", 1, "px/s", None),
            spec("block_position", 2, "px", 2.0),
            spec("block_angle", 3, "rad", 0.02),
            spec("block_velocity", 4, "px/s, px/s, rad/s", None),
            spec("coverage", 5, "fraction", 0.01),  # above 0.95 is success
        ]

    # ------------------------------------------------------------------ how is the scene built?
    def perturbation_space(self) -> PerturbationSpace | None:
        return PERTURBATION_SPACE

    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        changed: dict[str, float | int | str] = {}
        if point is not None:
            PERTURBATION_SPACE.validate_point(point)
            # Only what differs, so a clean scene has the same recipe as before there were axes.
            changed = {k: v for k, v in point.values.items() if v != NOMINAL[k]}
        return ConstructionRecipe(
            builder=BUILDER,
            builder_version=__version__,
            params={
                "id": "gym_pusht/PushT-v0",
                "obs_type": "pixels_agent_pos",
                "observation_width": 96,
                "observation_height": 96,
                "max_episode_steps": MAX_STEPS,
                **changed,
            },
        )

    def build(self, recipe: ConstructionRecipe) -> None:
        if recipe.builder != BUILDER:
            raise ValueError(f"recipe is for {recipe.builder!r}, not {BUILDER!r}")
        self._visual = {k: v for k, v in recipe.params.items() if k in NOMINAL}
        params = {k: v for k, v in recipe.params.items() if k not in NOMINAL}
        if self._env is not None and self._params == params:
            return
        import gym_pusht  # noqa: F401  (registers the environment)
        import gymnasium as gym

        self.close()
        self._env = gym.make(**params)
        self._params = params
        self._apply_gain()

    # ------------------------------------------------------------------ drift bench
    def plant_bug(self, name: str) -> bool:
        """Planted bugs for `faultline experiment drift-bugs`. PushT has no soft reset."""
        if name != "controller_gain":
            return False
        self._gain = 1.1
        self._apply_gain()
        return True

    def _apply_gain(self) -> None:
        gain = getattr(self, "_gain", 1.0)
        if self._env is not None and gain != 1.0:
            sim = self._env.unwrapped
            sim.k_p, sim.k_v = 100 * gain, 20 * gain  # gym-pusht's PD gains

    # ------------------------------------------------------------------ running an episode
    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        if initial_state_id is not None:
            raise ValueError("PushT has no named starting scenes; the seed chooses the scene")
        self._seed = seed
        self._actions = []
        observation, _ = self._env.reset(seed=seed)  # rebuilds the whole pymunk space
        self._history.clear()
        self._history.extend([observation] * N_OBS_STEPS)  # LeRobot also repeats the first one
        return self._observe()

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        info, reward, terminated = self._advance(action)
        success = bool(info["is_success"])
        return StepOutput(
            observation=self._observe(),
            channels={**self._state(), "coverage": np.array([info["coverage"]])},
            # The time limit is not reported here: FaultLine applies the step budget itself.
            done=terminated,
            success=success,
            reward=reward,
            info={"termination": "success" if success else None, "contacts": info["n_contacts"]},
        )

    def _advance(self, action: Array) -> tuple[dict[str, Any], float, bool]:
        action = np.array(action, dtype=np.float64)
        observation, reward, terminated, _, info = self._env.step(action)
        self._actions.append(action)
        self._history.append(observation)
        return info, float(reward), bool(terminated)

    def _state(self) -> dict[str, Array]:
        sim = self._env.unwrapped
        return {
            "agent_position": np.array(sim.agent.position),
            "agent_velocity": np.array(sim.agent.velocity),
            "block_position": np.array(sim.block.position),
            "block_angle": np.array([sim.block.angle]),
            "block_velocity": np.array([*sim.block.velocity, sim.block.angular_velocity]),
        }

    def _observe(self) -> Observation:
        """The last N_OBS_STEPS observations, oldest first."""
        return Observation(
            arrays={
                "pixels": perturb_image(
                    np.stack([o["pixels"] for o in self._history]), self._visual
                ),
                "agent_pos": np.stack([o["agent_pos"] for o in self._history]),
            }
        )

    # ------------------------------------------------------------------ saving and restoring state
    def snapshot(self) -> Snapshot:
        """The seed and every action since the reset, plus the state they must lead back to.

        pymunk's own pickle is not usable: the block jumps by its centre-of-gravity offset on the
        next step, and even with the pose repaired, runs in contact continue differently. Repeating
        the actions through the same wrappers also restores contacts, the time-limit counter, the
        random generator, and the observation history.
        """
        return {
            "seed": np.array(self._seed, dtype=np.int64),
            "actions": np.array(self._actions, dtype=np.float64).reshape(-1, 2),
            **{f"expected_{name}": value for name, value in self._state().items()},
        }

    def restore(self, snapshot: Snapshot) -> Observation:
        self.reset(int(snapshot["seed"]))
        for action in np.asarray(snapshot["actions"]):
            self._advance(action)
        for name, value in self._state().items():
            expected = np.asarray(snapshot[f"expected_{name}"])
            if not np.allclose(value, expected, rtol=0.0, atol=1e-9):
                raise RuntimeError(
                    f"repeating the actions gave {name}={value}, but the snapshot has {expected}; "
                    "the physics does not repeat on this machine or library version"
                )
        return self._observe()

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
        self._env = None
        self._params = None
