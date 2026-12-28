"""Visual perturbations of PushT, applied to the rendered image.

They change what the policy sees and nothing else. The same function edits recorded demonstrations, so
a repair trains on exactly the images that the simulator shows, with actions that stay correct.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from faultline.schema import AxisKind, PerturbationAxis, PerturbationSpace

MAX_SHIFT = 16


def _gain(name: str, low: float, high: float) -> PerturbationAxis:
    return PerturbationAxis(name=name, kind=AxisKind.CONTINUOUS, low=low, high=high, nominal=1.0)


def _shift(name: str) -> PerturbationAxis:
    return PerturbationAxis(
        name=name,
        kind=AxisKind.DISCRETE,
        low=-MAX_SHIFT,
        high=MAX_SHIFT,
        nominal=0,
        units="px",
    )


# brightness: multiplier on every colour. red, blue: multiplier on one colour, as with a wrong white
# balance. shift_x, shift_y: the camera moved, so the image moves right or down by whole pixels.
PERTURBATION_SPACE = PerturbationSpace(
    name="faultline-pusht/image",
    version="1",
    axes=(
        _gain("brightness", 0.3, 1.5),
        _gain("red", 0.3, 1.5),
        _gain("blue", 0.3, 1.5),
        _shift("shift_x"),
        _shift("shift_y"),
    ),
)
NOMINAL = PERTURBATION_SPACE.nominal_point().values


def perturb_image(
    image: NDArray[np.uint8], values: Mapping[str, float | int | str]
) -> NDArray[np.uint8]:
    """``image`` (..., height, width, RGB) as the camera would show it under ``values``."""
    v = {name: float(values.get(name, nominal)) for name, nominal in NOMINAL.items()}
    if all(v[name] == float(nominal) for name, nominal in NOMINAL.items()):
        return image
    gains = np.array([v["red"], 1.0, v["blue"]]) * v["brightness"]
    result = np.clip(np.rint(image.astype(np.float64) * gains), 0, 255).astype(np.uint8)
    for axis, shift in ((-2, int(v["shift_x"])), (-3, int(v["shift_y"]))):
        if shift:
            size = result.shape[axis]
            # Pixels that come into view repeat the edge.
            source = np.clip(np.arange(size) - shift, 0, size - 1)
            result = np.take(result, source, axis=axis)
    return result
