"""Build-time perturbations for LIBERO scenes.

They edit the compiled MuJoCo model after LIBERO builds it, so they are part of the construction
recipe and are re-applied identically on every build and replay. The axes mirror the camera and
lighting shifts that LIBERO-plus showed VLA policies are sensitive to.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from faultline.schema import AxisKind, PerturbationAxis, PerturbationPoint, PerturbationSpace

CAMERA = "agentview"

# camera_d{x,y,z}: agent-view camera shift in world coordinates (metres).
# light_scale: multiplier on every light's diffuse colour.
PERTURBATION_SPACE = PerturbationSpace(
    name="faultline-libero/scene",
    version="1",
    axes=(
        PerturbationAxis(
            name="camera_dx",
            kind=AxisKind.CONTINUOUS,
            low=-0.10,
            high=0.10,
            nominal=0.0,
            units="m",
        ),
        PerturbationAxis(
            name="camera_dy",
            kind=AxisKind.CONTINUOUS,
            low=-0.10,
            high=0.10,
            nominal=0.0,
            units="m",
        ),
        PerturbationAxis(
            name="camera_dz",
            kind=AxisKind.CONTINUOUS,
            low=-0.10,
            high=0.10,
            nominal=0.0,
            units="m",
        ),
        PerturbationAxis(
            name="light_scale",
            kind=AxisKind.CONTINUOUS,
            low=0.2,
            high=1.6,
            nominal=1.0,
        ),
    ),
)


class ModelArrays(Protocol):
    """The parts of ``mujoco.MjModel`` the perturbations touch."""

    cam_pos: NDArray[Any]
    light_diffuse: NDArray[Any]


def apply_scene_perturbation(
    model: ModelArrays, camera_id: int, values: Mapping[str, float | int | str]
) -> None:
    """Apply a perturbation point in place to a freshly built model."""
    PERTURBATION_SPACE.validate_point(PerturbationPoint(values=dict(values)))
    offset = np.array(
        [float(values.get(f"camera_d{axis}", 0.0)) for axis in "xyz"], dtype=np.float64
    )
    model.cam_pos[camera_id] = model.cam_pos[camera_id] + offset
    model.light_diffuse[:] = model.light_diffuse * float(values.get("light_scale", 1.0))
