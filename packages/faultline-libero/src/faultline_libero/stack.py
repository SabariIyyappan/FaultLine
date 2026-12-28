"""LIBERO + SmolVLA as a FaultLine stack.

Configured through environment variables, so every FaultLine command, and the fresh process the
conformance kit starts, sees the same stack:

=================================  ===================================================
``FAULTLINE_LIBERO_SUITE``         LIBERO suite (default ``libero_spatial``)
``FAULTLINE_LIBERO_TASK``          task index within the suite (default ``0``)
``FAULTLINE_LIBERO_IMAGE_SIZE``    camera resolution (default ``360``, as LeRobot eval)
``FAULTLINE_POLICY_CHECKPOINT``    Hub repo or local path (default ``lerobot/smolvla_libero``)
``FAULTLINE_POLICY_REVISION``      Hub revision (default: a pinned commit)
``FAULTLINE_POLICY_DEVICE``        ``cuda`` or ``cpu`` (default: CUDA when available)
``FAULTLINE_DETERMINISTIC``        ``1`` for deterministic PyTorch kernels
=================================  ===================================================
"""

from __future__ import annotations

import os

import numpy as np

from faultline.oracles import DroppedObjectOracle, NearMissOracle, TaskOutcomeOracle
from faultline.stacks import Stack
from faultline_libero.env import LiberoEnv

DEFAULT_CHECKPOINT = "lerobot/smolvla_libero"
DEFAULT_REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
SMOLVLA_RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
"""The rename map lerobot/smolvla_libero was trained with (its train_config.json)."""


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


def make_smolvla_stack() -> Stack:
    try:
        from faultline_lerobot.policy import LeRobotPolicy
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "the libero-smolvla stack needs faultline-libero[smolvla]"
        ) from error
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors

    suite = _env("FAULTLINE_LIBERO_SUITE", "libero_spatial")
    env = LiberoEnv(
        suite,
        int(_env("FAULTLINE_LIBERO_TASK", "0")),
        image_size=int(_env("FAULTLINE_LIBERO_IMAGE_SIZE", "360")),
    )
    checkpoint = _env("FAULTLINE_POLICY_CHECKPOINT", DEFAULT_CHECKPOINT)
    revision = os.environ.get("FAULTLINE_POLICY_REVISION") or (
        DEFAULT_REVISION if checkpoint == DEFAULT_CHECKPOINT else None
    )
    policy = LeRobotPolicy(
        checkpoint,
        revision=revision,
        device=os.environ.get("FAULTLINE_POLICY_DEVICE") or None,
        rename_map=SMOLVLA_RENAME_MAP if checkpoint == DEFAULT_CHECKPOINT else None,
        deterministic=_env("FAULTLINE_DETERMINISTIC", "0") == "1",
    )
    env_pre, env_post = make_env_pre_post_processors(
        env_cfg=LiberoEnvConfig(task=suite), policy_cfg=policy.config
    )
    policy.env_preprocessor, policy.env_postprocessor = env_pre, env_post
    return Stack(
        name="libero-smolvla",
        env=env,
        policy=policy,
        # The first one that flags a failure names it.
        oracles=[
            DroppedObjectOracle(
                env.object_positions,
                gripper=lambda output: output.channels["eef_pos"],
                opening=lambda output: float(np.ptp(output.channels["gripper_qpos"])),
            ),
            TaskOutcomeOracle(),
            NearMissOracle(env.max_steps),
        ],
        max_steps=env.max_steps,
        initial_state_ids=env.initial_state_ids,
    )
