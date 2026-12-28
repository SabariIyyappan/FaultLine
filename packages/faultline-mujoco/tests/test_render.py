from __future__ import annotations

import gc

import numpy as np
import pytest

from faultline.schema import PerturbationPoint
from faultline_mujoco.env import ToyPushEnv


def _env(light: float) -> ToyPushEnv:
    env = ToyPushEnv()
    env.build(env.recipe(PerturbationPoint(values={"light": light})))
    env.reset(1, "init-0")
    return env


@pytest.mark.parametrize("how", ["close", "rebuild", "garbage"])
def test_closing_one_environment_leaves_the_other_alone(how: str) -> None:
    """MuJoCo 3.17 freed the other renderer's objects, and its next image was garbage."""
    kept = _env(0.8)
    before = kept.reset(1, "init-0").arrays["image"].copy()
    other = _env(0.08)
    kept.reset(1, "init-0")  # its context is now the current one
    if how == "close":
        other.close()
    elif how == "rebuild":
        other.build(other.recipe(None))
    else:
        other.__dict__["itself"] = other  # only the garbage collector can free it
        del other
        gc.collect()
    np.testing.assert_array_equal(kept.reset(1, "init-0").arrays["image"], before)
    kept.close()
