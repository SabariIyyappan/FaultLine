"""A tiny, dependency-free stack for testing the core.

A 1-D point must reach ``x >= 1``. The policy pushes right with noise; a 'wind' perturbation pushes
left. Observation noise is derived from per-step draws.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from faultline.adapters import Array, InferenceOutput, Observation, Snapshot, StepOutput
from faultline.schema import (
    ActionChunkConfig,
    AxisKind,
    ChannelLayer,
    ChannelSpec,
    ConstructionRecipe,
    EnvCapabilities,
    EnvIdentity,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
    PolicyCapabilities,
    PolicyIdentity,
)


class FakeEnv:
    def __init__(self) -> None:
        self.wind = 0.0
        self.x = 0.0
        self.step_index = 0
        self.seed = 0

    def identity(self) -> EnvIdentity:
        return EnvIdentity(benchmark="fake", task="reach", env_seed=self.seed)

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
                name="x",
                order=0,
                side="env",
                layer=ChannelLayer.ROBOT_OBJECT_STATE,
                default_tolerance=1e-12,
                trajectory_tolerance=1e-3,
            )
        ]

    def perturbation_space(self) -> PerturbationSpace:
        return PerturbationSpace(
            name="fake",
            version="1",
            axes=(
                PerturbationAxis(
                    name="wind", kind=AxisKind.CONTINUOUS, low=0.0, high=1.0, nominal=0.0
                ),
            ),
        )

    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        wind = float((point.values if point else {}).get("wind", 0.0))
        return ConstructionRecipe(builder="fake", builder_version="1", params={"wind": wind})

    def build(self, recipe: ConstructionRecipe) -> None:
        wind = recipe.params["wind"]
        assert isinstance(wind, float)
        self.wind = wind

    def _obs(self) -> Observation:
        draw = np.random.default_rng([self.seed, 99, self.step_index]).normal(0, 0.01)
        return Observation(arrays={"x": np.array([self.x + draw])})

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        self.seed, self.x, self.step_index = seed, 0.0, 0
        return self._obs()

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        self.x += float(action[0]) * 0.1 - self.wind * 0.1
        self.step_index += 1
        success = self.x >= 1.0
        return StepOutput(
            observation=self._obs(),
            channels={"x": np.array([self.x])},
            done=success,
            success=success,
        )

    def snapshot(self) -> Snapshot:
        return {"x": np.array([self.x]), "meta": np.array([self.step_index, self.seed])}

    def restore(self, snapshot: Snapshot) -> Observation:
        self.x = float(snapshot["x"][0])
        self.step_index, self.seed = (int(v) for v in snapshot["meta"])
        return self._obs()

    def close(self) -> None:
        pass


class FakePolicy:
    def identity(self) -> PolicyIdentity:
        return PolicyIdentity(
            name="fake",
            checkpoint="none",
            action_chunk=ActionChunkConfig(chunk_size=4, n_action_steps=2),
        )

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(stochastic_input_control=True, deterministic_inference=True)

    def channels(self) -> Sequence[ChannelSpec]:
        return [
            ChannelSpec(
                name="obs_x",
                order=1,
                side="policy",
                layer=ChannelLayer.MODEL_INPUT,
                default_tolerance=1e-12,
            )
        ]

    def reset(self) -> None:
        pass

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array:
        return rng.standard_normal((4, 1))

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        noise = stochastic_input if stochastic_input is not None else np.zeros((4, 1))
        chunk = np.ones((4, 1)) + 0.5 * noise
        return InferenceOutput(
            action_chunk=chunk,
            stochastic_input=noise,
            channels={"obs_x": np.asarray(observation.arrays["x"])},
        )
