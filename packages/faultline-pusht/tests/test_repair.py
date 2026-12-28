from __future__ import annotations

import numpy as np
import pytest

from faultline.schema import (
    AxisRange,
    EnvIdentity,
    PerturbationPoint,
    PolicyIdentity,
    RepairPlan,
    RepairTarget,
)
from faultline_pusht.perturbations import PERTURBATION_SPACE
from faultline_pusht.repair import edited_copies, sample_values


def test_training_values_stay_inside_the_plan() -> None:
    plan = RepairPlan(
        created_at="now",
        stack="pusht",
        base_policy=PolicyIdentity(name="diffusion", checkpoint="base"),
        env_identity=EnvIdentity(benchmark="gym_pusht", task="PushT-v0"),
        space=PERTURBATION_SPACE,
        targets=(
            RepairTarget(
                capsule_id="a" * 64,
                failure_mode="timeout",
                seed=0,
                point=PerturbationPoint(values={"brightness": 0.5}),
            ),
        ),
        training_ranges=(
            AxisRange(axis="brightness", low=0.45, high=1.0),
            AxisRange(axis="shift_x", low=0, high=4),
        ),
        max_steps=300,
    )
    rng = np.random.default_rng(0)
    samples = [sample_values(plan, rng) for _ in range(300)]
    assert all(plan.trains_on(PerturbationPoint(values=dict(v))) for v in samples)
    assert {v["shift_x"] for v in samples} == {0, 1, 2, 3, 4}
    assert min(v["brightness"] for v in samples) < 0.5


def test_clean_share() -> None:
    assert edited_copies(206, 0.5) == 206
    assert edited_copies(100, 0.25) == 300
    with pytest.raises(ValueError, match="above 0"):
        edited_copies(10, 0.0)
