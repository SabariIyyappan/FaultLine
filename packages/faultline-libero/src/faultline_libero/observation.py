"""Turn raw LIBERO observations into what LeRobot-trained policies expect.

This mirrors LeRobot's LIBERO integration (``lerobot.sim.integrations.libero``, Apache-2.0):
images rotated by 180 degrees, and an 8-D state of end-effector position, end-effector
orientation as axis-angle, and the two gripper joint positions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_CAMERAS: Mapping[str, str] = {
    "agentview_image": "image",
    "robot0_eye_in_hand_image": "image2",
}
"""Raw LIBERO camera observation -> FaultLine observation array name."""
STATE_KEY = "state"


def quat_to_axisangle(quat: NDArray[Any]) -> NDArray[np.float32]:
    """xyzw quaternion to axis-angle, zero near the identity (as robosuite's ``quat2axisangle``)."""
    quat = np.asarray(quat, dtype=np.float32)
    w = np.clip(quat[..., 3], -1.0, 1.0)
    den = np.sqrt(np.maximum(1.0 - w * w, 0.0))
    scale = np.divide(2.0 * np.arccos(w), den, out=np.zeros_like(den), where=den > 1e-10)
    return (quat[..., :3] * scale[..., None]).astype(np.float32)


def policy_state(raw: Mapping[str, Any]) -> NDArray[np.float32]:
    """The 8-D proprioceptive state LeRobot's LIBERO policies are trained on."""
    return np.concatenate(
        (
            np.asarray(raw["robot0_eef_pos"], dtype=np.float32),
            quat_to_axisangle(raw["robot0_eef_quat"]),
            np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32),
        )
    ).astype(np.float32)


def policy_observation(
    raw: Mapping[str, Any], cameras: Mapping[str, str] = DEFAULT_CAMERAS, *, flip: bool = True
) -> dict[str, NDArray[Any]]:
    """Observation arrays for the policy: rotated HWC uint8 images plus the 8-D state."""
    arrays: dict[str, NDArray[Any]] = {}
    for raw_name, name in cameras.items():
        image = np.asarray(raw[raw_name])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{raw_name}: expected HWC uint8 RGB, got {image.shape} {image.dtype}")
        arrays[name] = np.ascontiguousarray(image[::-1, ::-1] if flip else image)
    arrays[STATE_KEY] = policy_state(raw)
    return arrays
