from __future__ import annotations

import pytest

from faultline.schema import (
    ActionChunkConfig,
    AxisKind,
    Capabilities,
    CapsuleManifest,
    ChannelSpec,
    ConstructionRecipe,
    EnvCapabilities,
    EnvIdentity,
    EpisodeInfo,
    Outcome,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
    PolicyCapabilities,
    PolicyIdentity,
    SourceRef,
)


@pytest.fixture
def space() -> PerturbationSpace:
    return PerturbationSpace(
        name="toy",
        version="1",
        axes=(
            PerturbationAxis(
                name="camera_yaw",
                kind=AxisKind.CONTINUOUS,
                units="deg",
                low=-10,
                high=10,
                nominal=0,
            ),
            PerturbationAxis(
                name="light", kind=AxisKind.CATEGORICAL, choices=("dim", "normal"), nominal="normal"
            ),
        ),
    )


@pytest.fixture
def manifest(space: PerturbationSpace) -> CapsuleManifest:
    return CapsuleManifest(
        faultline_version="0.1.0",
        captured_at="2026-12-17T00:00:00Z",
        source=SourceRef(eval_id="eval-1", episode_id="ep-3", failure_source="evaluation"),
        policy=PolicyIdentity(
            name="toy-policy",
            checkpoint="local:toy",
            content_hash="0" * 64,
            action_chunk=ActionChunkConfig(chunk_size=8, n_action_steps=4),
            versions={"numpy": "2.0"},
        ),
        env=EnvIdentity(benchmark="toy", task="push", versions={"mujoco": "3.2"}, env_seed=7),
        recipe=ConstructionRecipe(
            builder="toy/push", builder_version="1", params={"camera_yaw": 4.0}
        ),
        capabilities=Capabilities(
            policy=PolicyCapabilities(stochastic_input_control=True, deterministic_inference=True),
            env=EnvCapabilities(
                snapshot_restore=True,
                restageable_initial_condition=True,
                deterministic_physics=True,
            ),
        ),
        channels=(ChannelSpec(name="qpos", order=0, side="env", default_tolerance=1e-9),),
        perturbation_space=space,
        perturbation_point=PerturbationPoint(values={"camera_yaw": 4.0}),
        episode=EpisodeInfo(seed=7, max_steps=150),
        outcome=Outcome(success=False, oracle="task_success", episode_length=120),
    )
