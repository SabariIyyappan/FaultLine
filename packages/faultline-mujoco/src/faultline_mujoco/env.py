# pyright: reportAttributeAccessIssue=false
# MuJoCo functions are compiled bindings that static type checkers cannot see.
"""EnvAdapter for the toy push task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from faultline.adapters import Array, Observation, Snapshot, StepOutput
from faultline.schema import (
    AxisKind,
    ChannelLayer,
    ChannelSpec,
    ConstructionRecipe,
    EnvCapabilities,
    EnvIdentity,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
)
from faultline_mujoco import __version__
from faultline_mujoco.render import IsolatedRenderer
from faultline_mujoco.scene import (
    BLOCK_HALF,
    BUILDER,
    BUILDER_VERSION,
    CONTROL_DT,
    IMAGE_SIZE,
    INITIAL_STATES,
    MAX_SPEED,
    PHYSICS_DT,
    PUSHER_START,
    TABLE_HALF,
    TARGET,
    TARGET_RADIUS,
    SceneParams,
    build_mjcf,
    model_hash,
)

_STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
_OBS_NOISE_STREAM = 7

PERTURBATION_SPACE = PerturbationSpace(
    name="faultline-toy-push",
    version="1",
    axes=(
        PerturbationAxis(
            name="camera_dx", kind=AxisKind.CONTINUOUS, units="m", low=-0.05, high=0.05, nominal=0.0
        ),
        PerturbationAxis(
            name="camera_dy", kind=AxisKind.CONTINUOUS, units="m", low=-0.05, high=0.05, nominal=0.0
        ),
        PerturbationAxis(
            name="camera_yaw", kind=AxisKind.CONTINUOUS, units="deg", low=-15, high=15, nominal=0.0
        ),
        PerturbationAxis(
            name="light",
            kind=AxisKind.CONTINUOUS,
            units="intensity",
            low=0.08,
            high=1.0,
            nominal=0.8,
        ),
        PerturbationAxis(
            name="obs_noise_std", kind=AxisKind.CONTINUOUS, units="pixel", low=0, high=60, nominal=0
        ),
    ),
)


class ToyPushEnv:
    """Planar pusher must push a red block onto a green target.

    Per-step observation noise is generated from a per-step seed. That seed is the step's
    *perturbation draw*: it is reported in :attr:`StepOutput.perturbation_draws` and, when supplied
    back to :meth:`step`, reproduces the exact same noise.
    """

    def __init__(self) -> None:
        self._recipe: ConstructionRecipe | None = None
        self._params = SceneParams()
        self._model: Any = None
        self._data: Any = None
        self._renderer: Any = None
        self._seed = 0
        self._step = 0
        self._initial_state_id: str | None = None
        self._last_draw = 0

    # ---------------------------------------------------------------- identity
    def identity(self) -> EnvIdentity:
        return EnvIdentity(
            benchmark="faultline-toy",
            task="push-block",
            task_version="1",
            versions={"mujoco": mujoco.__version__, "faultline-mujoco": __version__},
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
            step_perturbations=True,
        )

    def channels(self) -> Sequence[ChannelSpec]:
        return [
            ChannelSpec(
                name="sim_state",
                order=0,
                side="env",
                layer=ChannelLayer.SCENE_STATE,
                default_tolerance=1e-9,
                description="Full MuJoCo integration state after the step.",
            ),
            ChannelSpec(
                name="pusher_pos",
                order=1,
                side="env",
                layer=ChannelLayer.ROBOT_OBJECT_STATE,
                units="m",
                default_tolerance=1e-9,
                trajectory_tolerance=0.005,
            ),
            ChannelSpec(
                name="block_pos",
                order=2,
                side="env",
                layer=ChannelLayer.ROBOT_OBJECT_STATE,
                units="m",
                default_tolerance=1e-9,
                trajectory_tolerance=0.005,
            ),
            ChannelSpec(
                name="image",
                order=3,
                side="env",
                layer=ChannelLayer.OBSERVATION,
                units="pixel",
                default_tolerance=0.0,
                description="Rendered overhead image after the step.",
            ),
        ]

    def perturbation_space(self) -> PerturbationSpace:
        return PERTURBATION_SPACE

    # ---------------------------------------------------------------- build
    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        values = dict(PERTURBATION_SPACE.nominal_point().values)
        if point is not None:
            PERTURBATION_SPACE.validate_point(point)
            values.update(point.values)
        params = SceneParams(**{k: float(v) for k, v in values.items()})
        xml = build_mjcf(params)
        return ConstructionRecipe(
            builder=BUILDER,
            builder_version=BUILDER_VERSION,
            params={k: float(v) for k, v in values.items()},
            model_hash=model_hash(xml),
            render_backend="mujoco.Renderer",
            image_size=(IMAGE_SIZE, IMAGE_SIZE),
        )

    def build(self, recipe: ConstructionRecipe) -> None:
        if recipe.builder != BUILDER or recipe.builder_version != BUILDER_VERSION:
            raise ValueError(f"recipe was made by {recipe.builder}@{recipe.builder_version}")
        if recipe == self._recipe:
            return
        params = SceneParams(**{k: float(v) for k, v in recipe.params.items()})  # type: ignore[arg-type]
        xml = build_mjcf(params)
        if recipe.model_hash is not None and model_hash(xml) != recipe.model_hash:
            raise ValueError("rebuilt model does not match the recipe's model hash")
        self.close()
        self._model = mujoco.MjModel.from_xml_string(xml)
        self._data = mujoco.MjData(self._model)
        self._renderer = IsolatedRenderer(self._model, IMAGE_SIZE, IMAGE_SIZE)
        self._recipe, self._params = recipe, params

    # ---------------------------------------------------------------- episode
    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        self._require_built()
        self._seed, self._step, self._initial_state_id = seed, 0, initial_state_id
        if initial_state_id is not None:
            block = INITIAL_STATES[initial_state_id]
        else:
            rng = np.random.default_rng([seed, 3])
            block = (float(rng.uniform(-0.1, 0.05)), float(rng.uniform(-0.1, 0.05)))
        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[:] = [PUSHER_START[0], PUSHER_START[1], block[0], block[1]]
        mujoco.mj_forward(self._model, self._data)
        return self._observe(self._default_draw())

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        self._require_built()
        command = np.clip(np.asarray(action, dtype=np.float64)[:2], -1.0, 1.0) * MAX_SPEED
        self._data.ctrl[:] = command
        for _ in range(round(CONTROL_DT / PHYSICS_DT)):
            mujoco.mj_step(self._model, self._data)
        self._step += 1
        draw = (
            int(perturbation_draws[0]) if perturbation_draws is not None else self._default_draw()
        )
        observation = self._observe(draw)
        block = self._block_pos()
        success = bool(np.linalg.norm(block - np.asarray(TARGET)) < TARGET_RADIUS - BLOCK_HALF / 2)
        off_table = bool(np.any(np.abs(block) > TABLE_HALF))
        termination = "success" if success else ("block_off_table" if off_table else None)
        return StepOutput(
            observation=observation,
            channels={
                "sim_state": self._physics_state(),
                "pusher_pos": self._data.qpos[0:2].copy(),
                "block_pos": block,
                "image": observation.arrays["image"],
            },
            done=success or off_table,
            success=success,
            perturbation_draws=np.array([draw], dtype=np.float64),
            info={"termination": termination},
        )

    def snapshot(self) -> Snapshot:
        self._require_built()
        return {
            "physics": self._physics_state(),
            "counters": np.array([self._step, self._seed, self._last_draw], dtype=np.int64),
        }

    def restore(self, snapshot: Snapshot) -> Observation:
        self._require_built()
        mujoco.mj_setState(self._model, self._data, np.asarray(snapshot["physics"]), _STATE_SPEC)
        mujoco.mj_forward(self._model, self._data)
        step, seed, draw = (int(v) for v in snapshot["counters"])
        self._step, self._seed = step, seed
        return self._observe(draw)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        self._model = self._data = self._renderer = None
        self._recipe = None

    # ---------------------------------------------------------------- internals
    def _require_built(self) -> None:
        if self._model is None:
            raise RuntimeError("call build() before using the environment")

    def _default_draw(self) -> int:
        rng = np.random.default_rng([self._seed, _OBS_NOISE_STREAM, self._step])
        return int(rng.integers(0, 2**31 - 1))

    def _physics_state(self) -> NDArray[np.float64]:
        size = mujoco.mj_stateSize(self._model, _STATE_SPEC)
        state = np.empty(size, dtype=np.float64)
        mujoco.mj_getState(self._model, self._data, state, _STATE_SPEC)
        return state

    def _block_pos(self) -> NDArray[np.float64]:
        return self._data.qpos[2:4].copy()

    def _observe(self, draw: int) -> Observation:
        self._last_draw = draw
        self._renderer.update_scene(self._data, camera="overhead")
        image = self._renderer.render().astype(np.float64)
        if self._params.obs_noise_std > 0:
            noise = np.random.default_rng(draw).normal(0.0, self._params.obs_noise_std, image.shape)
            image = image + noise
        pixels = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        return Observation(
            arrays={
                "image": pixels,
                "pusher_pos": self._data.qpos[0:2].copy(),
                "target": np.asarray(TARGET, dtype=np.float64),
            },
            instruction="push the red block onto the green target",
        )
