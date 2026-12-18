"""MJCF scene for the toy push task, built from a construction recipe."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

BUILDER = "faultline-mujoco/push"
BUILDER_VERSION = "1"

TABLE_HALF = 0.45
TARGET = (0.2, 0.2)
TARGET_RADIUS = 0.05
PUSHER_START = (-0.25, -0.25)
BLOCK_HALF = 0.03
CAMERA_HEIGHT = 1.0
CAMERA_FOVY = 60.0
IMAGE_SIZE = 64
CONTROL_DT = 0.05
PHYSICS_DT = 0.002
MAX_SPEED = 0.4


@dataclass(frozen=True)
class SceneParams:
    """Build-time scene parameters. Every field is a potential perturbation."""

    camera_dx: float = 0.0
    camera_dy: float = 0.0
    camera_yaw: float = 0.0
    light: float = 0.8
    obs_noise_std: float = 0.0
    """Per-step pixel noise; stored in the recipe so the build fully describes the scene."""


def build_mjcf(params: SceneParams) -> str:
    yaw = math.radians(params.camera_yaw)
    cos, sin = math.cos(yaw), math.sin(yaw)
    light = params.light
    ambient = 0.3 * light
    return f"""<mujoco model="faultline-toy-push">
  <option timestep="{PHYSICS_DT}" integrator="implicitfast"/>
  <visual>
    <global offwidth="{IMAGE_SIZE}" offheight="{IMAGE_SIZE}"/>
    <headlight ambient="{ambient:.6f} {ambient:.6f} {ambient:.6f}" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <worldbody>
    <light name="key" directional="true" pos="0 0 2" dir="0 0 -1"
           diffuse="{light:.6f} {light:.6f} {light:.6f}" specular="0 0 0"/>
    <geom name="table" type="plane" size="{TABLE_HALF + 0.15} {TABLE_HALF + 0.15} 0.01"
          rgba="0.55 0.55 0.6 1" contype="0" conaffinity="0"/>
    <geom name="target" type="cylinder" pos="{TARGET[0]} {TARGET[1]} 0.0005"
          size="{TARGET_RADIUS} 0.0005" rgba="0.2 0.75 0.2 1" contype="0" conaffinity="0"/>
    <body name="pusher" pos="0 0 0.03">
      <joint name="pusher_x" type="slide" axis="1 0 0" damping="1"/>
      <joint name="pusher_y" type="slide" axis="0 1 0" damping="1"/>
      <geom name="pusher" type="cylinder" size="0.025 0.02" rgba="0.2 0.3 0.9 1" mass="1"/>
    </body>
    <body name="block" pos="0 0 0.03">
      <joint name="block_x" type="slide" axis="1 0 0" damping="3"/>
      <joint name="block_y" type="slide" axis="0 1 0" damping="3"/>
      <geom name="block" type="box" size="{BLOCK_HALF} {BLOCK_HALF} 0.025"
            rgba="0.9 0.1 0.1 1" mass="0.3"/>
    </body>
    <camera name="overhead" pos="{params.camera_dx:.6f} {params.camera_dy:.6f} {CAMERA_HEIGHT}"
            xyaxes="{cos:.9f} {sin:.9f} 0 {-sin:.9f} {cos:.9f} 0" fovy="{CAMERA_FOVY}"/>
  </worldbody>
  <actuator>
    <velocity name="vx" joint="pusher_x" kv="40" ctrlrange="-{MAX_SPEED} {MAX_SPEED}"/>
    <velocity name="vy" joint="pusher_y" kv="40" ctrlrange="-{MAX_SPEED} {MAX_SPEED}"/>
  </actuator>
</mujoco>
"""


def model_hash(xml: str) -> str:
    return hashlib.sha256(xml.encode("utf-8")).hexdigest()


def meters_per_pixel() -> float:
    """Nominal image scale at the height of the block's top face."""
    depth = CAMERA_HEIGHT - 0.055
    return 2.0 * depth * math.tan(math.radians(CAMERA_FOVY) / 2.0) / IMAGE_SIZE


# Fixed initial states, in the spirit of LIBERO's benchmark init states.
INITIAL_STATES: dict[str, tuple[float, float]] = {
    f"init-{i}": (x, y)
    for i, (x, y) in enumerate(
        [
            (-0.05, -0.05),
            (0.0, -0.08),
            (-0.08, 0.0),
            (0.03, -0.04),
            (-0.04, 0.03),
            (-0.1, -0.06),
            (-0.06, -0.1),
            (0.05, 0.0),
            (0.0, 0.05),
            (-0.02, -0.02),
        ]
    )
}
