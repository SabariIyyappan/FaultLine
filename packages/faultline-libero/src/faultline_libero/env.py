"""EnvAdapter for LIBERO tasks, matching LeRobot's LIBERO evaluation setup.

Defaults follow ``lerobot.envs.configs.LiberoEnvConfig`` and ``lerobot.sim.integrations.libero``:
360x360 cameras, 20 Hz relative end-effector control, hard resets, a fixed initial state per
episode, and 10 no-op settle steps after reset.

Dynamic state is more than MuJoCo's state. robosuite keeps a step counter and clock, the Panda
gripper integrates its command in ``current_action``, and every sensor has its own sampling clock
and holds its last reading, which lags the physics. Snapshots capture all of it. Whether that is
complete for a given task is not assumed: ``faultline adapter check`` measures it.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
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
from faultline_libero import __version__
from faultline_libero.observation import DEFAULT_CAMERAS, policy_observation
from faultline_libero.perturbations import CAMERA, PERTURBATION_SPACE, apply_scene_perturbation
from faultline_libero.setup import ensure_libero_config, load_initial_states

BUILDER = "faultline-libero/task"
OBSERVED = "observed_"
NOOP_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
TASK_SUITE_MAX_STEPS: Mapping[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
"""Per-suite step budgets used by LeRobot's LIBERO evaluation."""


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LiberoEnv:
    """One LIBERO task as a FaultLine :class:`~faultline.adapters.EnvAdapter`."""

    def __init__(
        self,
        suite: str = "libero_spatial",
        task_id: int = 0,
        *,
        image_size: int = 360,
        cameras: Mapping[str, str] = DEFAULT_CAMERAS,
        control_freq: int = 20,
        settle_steps: int = 10,
    ) -> None:
        ensure_libero_config()
        from libero.libero import benchmark, get_libero_path

        # robosuite sets MUJOCO_GL when imported. Import it before any recipe records the render
        # backend, or recipes would depend on whether the environment was already built.
        from libero.libero.envs import OffScreenRenderEnv

        suites = benchmark.get_benchmark_dict()
        if suite not in suites:
            raise ValueError(f"unknown LIBERO suite {suite!r}; available: {sorted(suites)}")
        self.suite_name, self.task_id = suite, task_id
        self.image_size, self.cameras = image_size, dict(cameras)
        self.control_freq, self.settle_steps = control_freq, settle_steps
        self._env_class: Any = OffScreenRenderEnv
        self._suite = suites[suite]()
        task = self._suite.get_task(task_id)
        self.task_name: str = task.name
        self.instruction: str = task.language
        self.bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        init_file = (
            Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        )
        self.initial_states = load_initial_states(init_file)
        self._asset_hashes = {"bddl": _sha256(self.bddl_file), "init_states": _sha256(init_file)}
        self._env: Any = None
        self._object_addresses: dict[str, int] | None = None
        self._recipe: ConstructionRecipe | None = None
        self._seed: int | None = None
        self._initial_state_id: str | None = None

    # ------------------------------------------------------------------ identity
    @property
    def initial_state_ids(self) -> tuple[str, ...]:
        return tuple(str(i) for i in range(len(self.initial_states)))

    @property
    def max_steps(self) -> int:
        return TASK_SUITE_MAX_STEPS.get(self.suite_name, 500)

    def identity(self) -> EnvIdentity:
        return EnvIdentity(
            benchmark="libero",
            suite=self.suite_name,
            task=self.task_name,
            task_version=self._asset_hashes["bddl"][:16],
            versions={
                "hf-libero": _version("hf-libero"),
                "robosuite": _version("robosuite"),
                "mujoco": _version("mujoco"),
                "faultline-libero": __version__,
            },
            reset_mode="hard",
            initial_state_id=self._initial_state_id,
            env_seed=self._seed,
        )

    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(
            snapshot_restore=True,
            restageable_initial_condition=True,
            deterministic_physics=True,
            build_time_perturbations=True,
            step_perturbations=False,
        )

    def channels(self) -> Sequence[ChannelSpec]:
        return [
            ChannelSpec(
                name="sim_qpos",
                order=0,
                side="env",
                layer=ChannelLayer.SCENE_STATE,
                default_tolerance=1e-9,
                description="Every generalized position in the scene: robot and objects.",
            ),
            ChannelSpec(
                name="eef_pos",
                order=1,
                side="env",
                layer=ChannelLayer.ROBOT_OBJECT_STATE,
                units="m",
                default_tolerance=1e-9,
                trajectory_tolerance=0.01,
            ),
            ChannelSpec(
                name="gripper_qpos",
                order=2,
                side="env",
                layer=ChannelLayer.ROBOT_OBJECT_STATE,
                units="m",
                default_tolerance=1e-9,
                trajectory_tolerance=0.005,
            ),
        ]

    def perturbation_space(self) -> PerturbationSpace:
        return PERTURBATION_SPACE

    # ------------------------------------------------------------------ build
    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        values = dict(PERTURBATION_SPACE.nominal_point().values)
        if point is not None:
            PERTURBATION_SPACE.validate_point(point)
            values.update(point.values)
        return ConstructionRecipe(
            builder=BUILDER,
            builder_version=__version__,
            params={
                "suite": self.suite_name,
                "task_id": self.task_id,
                "control_freq": self.control_freq,
                "settle_steps": self.settle_steps,
                "cameras": dict(self.cameras),
                **{k: float(v) for k, v in values.items()},
            },
            asset_hashes=dict(self._asset_hashes),
            render_backend=f"mujoco/{os.environ.get('MUJOCO_GL', 'default')}",
            image_size=(self.image_size, self.image_size),
        )

    def build(self, recipe: ConstructionRecipe) -> None:
        if recipe.builder != BUILDER:
            raise ValueError(f"recipe is for {recipe.builder!r}, not {BUILDER!r}")
        params = recipe.params
        if (params.get("suite"), params.get("task_id")) != (self.suite_name, self.task_id):
            raise ValueError("recipe is for a different LIBERO task than this adapter")
        if recipe.asset_hashes and recipe.asset_hashes != self._asset_hashes:
            raise ValueError(
                "installed LIBERO assets differ from the ones the recipe was built with"
            )
        self._recipe = recipe
        if self._env is None:
            self._env = self._env_class(
                bddl_file_name=str(self.bddl_file),
                camera_heights=self.image_size,
                camera_widths=self.image_size,
                control_freq=self.control_freq,
                hard_reset=not getattr(self, "_soft_reset", False),
            )

    # ------------------------------------------------------------------ drift bench
    def plant_bug(self, name: str) -> bool:
        """Planted bugs for `faultline experiment drift-bugs`."""
        if name == "soft_reset":
            self._soft_reset = True
            self.close()  # rebuilt on the next build(), without hard resets
            return True
        if name == "controller_gain":
            self._gain = 1.1
            return True
        return False

    def _require_env(self) -> Any:
        if self._env is None or self._recipe is None:
            raise RuntimeError("call build() before using the environment")
        return self._env

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        env = self._require_env()
        assert self._recipe is not None
        env.seed(seed)
        env.reset()  # hard reset: LIBERO rebuilds the model, so re-apply the recipe below
        raw_model = env.sim.model._model
        camera_id = int(env.sim.model.camera_name2id(CAMERA))
        perturbation = {
            axis.name: self._recipe.params.get(axis.name, axis.nominal)
            for axis in PERTURBATION_SPACE.axes
        }
        apply_scene_perturbation(raw_model, camera_id, perturbation)  # type: ignore[arg-type]
        env.sim.forward()
        if initial_state_id is not None:
            index = int(initial_state_id)
            raw = env.set_init_state(self.initial_states[index % len(self.initial_states)])
        else:
            raw = env.env._get_observations(force_update=True)
        for _ in range(self.settle_steps):
            raw, _, _, _ = env.step(np.asarray(NOOP_ACTION))
        for robot in env.robots:
            robot.controller.use_delta = True
            gain = getattr(self, "_gain", 1.0)
            if gain != 1.0:  # planted bug: a hard reset rebuilt the controller, so apply again
                robot.controller.kp = np.asarray(robot.controller.kp) * gain
        self._seed, self._initial_state_id = seed, initial_state_id
        return self._observation(raw)

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        env = self._require_env()
        command = np.asarray(action, dtype=np.float64).reshape(-1)
        raw, reward, done, _ = env.step(command)
        success = bool(env.check_success())
        termination = "success" if success else ("horizon" if done else None)
        return StepOutput(
            observation=self._observation(raw),
            channels=self._channels(raw),
            done=bool(done or success),
            success=success,
            reward=float(reward),
            info={"termination": termination},
        )

    def snapshot(self) -> Snapshot:
        import mujoco

        env = self._require_env()
        inner = env.env
        model, data = inner.sim.model._model, inner.sim.data._data
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        physics = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
        mujoco.mj_getState(model, data, physics, spec)
        grippers = [
            np.asarray(getattr(robot.gripper, "current_action", np.zeros(0)), dtype=np.float64)
            for robot in inner.robots
        ]
        sensors = self._sensors()
        return {
            **{
                f"{OBSERVED}{name}": np.array(sensor._current_observed_value)
                for name, sensor in sensors.items()
            },
            "sensor_clock": np.array(
                [
                    [s._time_since_last_sample, s._current_delay, float(s._sampled)]
                    for s in sensors.values()
                ],
                dtype=np.float64,
            ),
            "physics": physics,
            "counters": np.array(
                [inner.timestep, inner.cur_time, float(inner.done)], dtype=np.float64
            ),
            "gripper": np.concatenate(grippers) if grippers else np.zeros(0),
        }

    def restore(self, snapshot: Snapshot) -> Observation:
        import mujoco

        env = self._require_env()
        inner = env.env
        model, data = inner.sim.model._model, inner.sim.data._data
        mujoco.mj_setState(
            model, data, np.asarray(snapshot["physics"]), mujoco.mjtState.mjSTATE_INTEGRATION
        )
        timestep, cur_time, done = (float(v) for v in snapshot["counters"])
        inner.timestep, inner.cur_time, inner.done = int(timestep), cur_time, bool(done)
        offset = 0
        gripper_state = np.asarray(snapshot["gripper"], dtype=np.float64)
        for robot in inner.robots:
            if hasattr(robot.gripper, "current_action"):
                size = np.asarray(robot.gripper.current_action).size
                robot.gripper.current_action = gripper_state[offset : offset + size].copy()
                offset += size
        inner.sim.forward()
        env.check_success()
        env._post_process()
        # Put back the readings the policy actually saw and the sampling phase. Forcing an update
        # instead would read newer values and advance every sensor's clock.
        clock = np.asarray(snapshot["sensor_clock"], dtype=np.float64)
        for (name, sensor), (elapsed, delay, sampled) in zip(
            self._sensors().items(), clock, strict=True
        ):
            value = np.array(snapshot[f"{OBSERVED}{name}"])
            sensor._current_observed_value = value
            inner._obs_cache[name] = value.copy()
            sensor._time_since_last_sample = float(elapsed)
            sensor._current_delay = float(delay)
            sensor._sampled = bool(sampled)
        return self._observation(inner._get_observations())

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def object_positions(self, output: StepOutput) -> dict[str, Array]:
        """Position of every free object in a step, read from the recorded scene state."""
        if self._object_addresses is None:
            inner = self._require_env().env
            self._object_addresses = {
                name: int(inner.sim.model.get_joint_qpos_addr(item.joints[0])[0])
                for name, item in inner.objects_dict.items()
                if item.joints
            }
        qpos = output.channels["sim_qpos"]
        return {name: qpos[i : i + 3] for name, i in self._object_addresses.items()}

    # ------------------------------------------------------------------ helpers
    def _sensors(self) -> dict[str, Any]:
        """robosuite's enabled observables, in a stable order."""
        observables = self._require_env().env._observables
        return {
            name: observables[name] for name in sorted(observables) if observables[name]._enabled
        }

    def _observation(self, raw: Mapping[str, Any]) -> Observation:
        return Observation(
            arrays=policy_observation(raw, self.cameras), instruction=self.instruction
        )

    def _channels(self, raw: Mapping[str, Any]) -> dict[str, Array]:
        env = self._require_env()
        return {
            "sim_qpos": np.array(env.sim.data.qpos, dtype=np.float64),
            "eef_pos": np.asarray(raw["robot0_eef_pos"], dtype=np.float64),
            "gripper_qpos": np.asarray(raw["robot0_gripper_qpos"], dtype=np.float64),
        }
