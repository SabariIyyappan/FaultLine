"""Environment adapter: ManiSkill3 (`PushCube-v1`) for FaultLine, on CPU or GPU physics.

ManiSkill simulates a batch of scenes together. FaultLine's episode is scene 0; the other scenes,
when ``FAULTLINE_MANISKILL_BATCH`` is above 1, start from their own seeds and receive the same
commands, so the GPU has the work of a parallel evaluation while one episode is recorded.
"""

from __future__ import annotations

import os
import platform
from collections.abc import Sequence
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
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
from faultline_maniskill import CONTROL_MODE, TASK, __version__

BUILDER = "maniskill3/gym"
LIBRARIES = ("mani_skill", "sapien", "torch", "numpy")
OTHER_SCENE_SEED = 1_000_003  # scene i starts from seed + i * OTHER_SCENE_SEED
STATE = "state"  # snapshot keys: state.<group>.<name>
MOLTENVK = Path("/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json")


def backend() -> str:
    chosen = os.environ.get("FAULTLINE_MANISKILL_BACKEND")
    if chosen:
        return chosen
    import torch

    return "physx_cuda" if torch.cuda.is_available() else "physx_cpu"


def batch() -> int:
    return int(os.environ.get("FAULTLINE_MANISKILL_BATCH", "1"))


def _versions() -> dict[str, str]:
    found = {"faultline-maniskill": __version__}
    for name in LIBRARIES:
        with suppress(PackageNotFoundError):
            found[name] = version(name)
    return found


class ManiskillEnv:
    def __init__(self) -> None:
        self._env: Any = None
        self._params: dict[str, Any] | None = None
        self._seed = 0
        self._actions: list[Array] = []
        self._backend = backend()
        self._batch = batch()

    # ------------------------------------------------------------------ what is this environment?
    def identity(self) -> EnvIdentity:
        versions = _versions()
        # Not library versions, but they decide how the physics runs, so a change must show.
        versions["physx_backend"] = self._backend
        versions["parallel_scenes"] = str(self._batch)
        return EnvIdentity(
            benchmark="maniskill3", task=TASK, versions=versions, env_seed=self._seed
        )

    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(
            snapshot_restore=True,  # by repeating the commands from the seed; see `snapshot`
            restageable_initial_condition=True,
            # PhysX on the CPU repeats bit for bit. On the GPU it is claimed only when measured
            # (set FAULTLINE_MANISKILL_DETERMINISTIC=1 after `faultline adapter check` passes).
            deterministic_physics=self._backend == "physx_cpu"
            or os.environ.get("FAULTLINE_MANISKILL_DETERMINISTIC") == "1",
        )

    def channels(self) -> Sequence[ChannelSpec]:
        """PhysX state is float32. "Exact" allows float32 rounding; the looser limits are 1 mm and
        0.01 rad, judgement calls for a 4 cm cube."""

        def spec(name: str, order: int, units: str, loose: float | None) -> ChannelSpec:
            return ChannelSpec(
                name=name,
                order=order,
                side="env",
                layer=ChannelLayer.ROBOT_OBJECT_STATE,
                units=units,
                default_tolerance=1e-6,
                trajectory_tolerance=loose,
            )

        return [
            spec("robot_qpos", 0, "rad, m", 0.01),
            spec("robot_qvel", 1, "rad/s, m/s", None),
            spec("cube_position", 2, "m", 0.001),
            spec("cube_orientation", 3, "quaternion", 0.01),
            spec("cube_velocity", 4, "m/s, rad/s", None),
        ]

    # ------------------------------------------------------------------ how is the scene built?
    def perturbation_space(self) -> PerturbationSpace | None:
        return None

    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        # Backend and batch are deliberately not here: they are how the scene runs, not what it
        # is, so a rerun may change them; the identity records them.
        return ConstructionRecipe(
            builder=BUILDER,
            builder_version=__version__,
            params={"id": TASK, "obs_mode": "state", "control_mode": CONTROL_MODE},
        )

    def build(self, recipe: ConstructionRecipe) -> None:
        if recipe.builder != BUILDER:
            raise ValueError(f"recipe is for {recipe.builder!r}, not {BUILDER!r}")
        if self._env is not None and self._params == recipe.params:
            return
        if platform.system() == "Darwin" and MOLTENVK.exists():
            # SAPIEN needs Vulkan even without cameras; on macOS it comes from MoltenVK.
            os.environ.setdefault("VK_ICD_FILENAMES", str(MOLTENVK))
            os.environ.setdefault("MVK_CONFIG_LOG_LEVEL", "0")  # MoltenVK logs to stdout
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401  (registers the tasks)

        self.close()
        params = dict(recipe.params)
        self._env = gym.make(
            params["id"],
            obs_mode=params["obs_mode"],
            control_mode=params["control_mode"],
            num_envs=self._batch,
            sim_backend=self._backend,
            render_backend="none" if platform.system() != "Darwin" else "sapien_cpu",
            max_episode_steps=1_000_000,  # FaultLine applies the step budget itself
        )
        self._params = params

    # ------------------------------------------------------------------ running an episode
    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        if initial_state_id is not None:
            raise ValueError("ManiSkill has no named starting scenes; the seed chooses the scene")
        self._seed = seed
        seeds = [seed + i * OTHER_SCENE_SEED for i in range(self._batch)]
        observation, _ = self._env.reset(seed=seeds)
        self._actions = []
        return self._observation(observation)

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        observation, reward, terminated, info = self._advance(action)
        success = bool(info["success"][0])
        return StepOutput(
            observation=self._observation(observation),
            channels=self._state(),
            done=bool(terminated[0]) or success,
            success=success,
            reward=float(reward[0]),
            info={"termination": "success" if success else None},
        )

    def _advance(self, action: Array) -> tuple[Any, Any, Any, Any]:
        import torch

        unwrapped = self._env.unwrapped
        command = np.asarray(action, dtype=np.float32).reshape(-1)
        self._actions.append(command)
        batched = torch.as_tensor(command, device=unwrapped.device).reshape(1, -1)
        observation, reward, terminated, _, info = self._env.step(
            batched.expand(self._batch, -1).contiguous()
        )
        return observation, reward, terminated, info

    def _observation(self, observation: Any) -> Observation:
        return Observation(arrays={"state": _numpy(observation[0])})

    def _state(self) -> dict[str, Array]:
        state = self._env.unwrapped.get_state_dict()
        robot = _numpy(state["articulations"]["panda"][0])
        cube = _numpy(state["actors"]["cube"][0])
        dof = (robot.size - 13) // 2  # root pose 7, root velocity 6, then qpos and qvel
        return {
            "robot_qpos": robot[13 : 13 + dof],
            "robot_qvel": robot[13 + dof :],
            "cube_position": cube[:3],
            "cube_orientation": cube[3:7],
            "cube_velocity": cube[7:13],
        }

    # ------------------------------------------------------------------ saving and restoring state
    def snapshot(self) -> Snapshot:
        """The seed and every command since the reset, plus every scene's state dictionary.

        ManiSkill's own state dictionary is not enough: restoring it on CPU physics changes the
        cube's spin by about 0.2% on the next step, because PhysX keeps contact and solver state it
        does not expose. Repeating the commands from the seed restores that too, where the physics
        repeats. The state dictionary is kept to check the result, and to fall back on.
        """
        flat: dict[str, Array] = {
            "seed": np.array(self._seed, dtype=np.int64),
            "actions": np.array(self._actions, dtype=np.float32).reshape(-1, len(self._actions[0]))
            if self._actions
            else np.zeros((0, 0), dtype=np.float32),
        }
        for group, entries in self._env.unwrapped.get_state_dict().items():
            for name, value in _flatten(entries):
                flat[f"{STATE}.{group}.{name}"] = _numpy(value)
        return flat

    def restore(self, snapshot: Snapshot) -> Observation:
        self.reset(int(snapshot["seed"]))
        observation: Any = None
        for action in np.asarray(snapshot["actions"]):
            observation, _, _, _ = self._advance(action)
        if observation is None:
            observation = self._env.unwrapped.get_obs()
        # A capsule from a larger batch keeps every scene; scene 0 comes first, so a rerun with
        # fewer scenes takes the first rows.
        saved = {
            k: np.asarray(v)[: self._batch]
            for k, v in snapshot.items()
            if k.startswith(f"{STATE}.")
        }
        now = {
            f"{STATE}.{group}.{name}": _numpy(value)
            for group, entries in self._env.unwrapped.get_state_dict().items()
            for name, value in _flatten(entries)
        }
        if all(np.array_equal(now[k], v) for k, v in saved.items()):
            return self._observation(observation)
        # The physics did not repeat (as on GPU physics): put the saved state back instead.
        self._set_state(saved)
        return self._observation(self._env.unwrapped.get_obs())

    def _set_state(self, saved: dict[str, Array]) -> None:
        import torch

        unwrapped = self._env.unwrapped
        nested: dict[str, Any] = {}
        for key, value in saved.items():
            node = nested
            *path, leaf = key.split(".")[1:]
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = torch.as_tensor(value, dtype=torch.float32, device=unwrapped.device)
        unwrapped.set_state_dict(nested)

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
        self._env = None
        self._params = None


def _numpy(value: Any) -> Array:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _flatten(entries: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(entries, dict):
        out: list[tuple[str, Any]] = []
        for name, value in entries.items():
            out.extend(_flatten(value, f"{prefix}{name}."))
        return out
    return [(prefix.rstrip("."), entries)]
