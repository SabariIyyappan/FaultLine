from __future__ import annotations

import pytest

from faultline.capabilities import (
    cap_level,
    max_reproduction_level,
    supports_action_replay,
    supports_policy_rerun,
)
from faultline.schema import (
    Capabilities,
    EnvCapabilities,
    PolicyCapabilities,
    ReproductionLevel,
)

L = ReproductionLevel


def caps(
    *, snapshot: bool, restage: bool, det_phys: bool, noise: bool, det_inf: bool
) -> Capabilities:
    return Capabilities(
        policy=PolicyCapabilities(stochastic_input_control=noise, deterministic_inference=det_inf),
        env=EnvCapabilities(
            snapshot_restore=snapshot,
            restageable_initial_condition=restage,
            deterministic_physics=det_phys,
        ),
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"snapshot": True, "restage": True, "det_phys": True, "noise": True, "det_inf": True},
            L.EXACT_EXECUTION_REPLAY,
        ),
        (
            {"snapshot": True, "restage": True, "det_phys": True, "noise": False, "det_inf": True},
            L.TRAJECTORY_REPLAY,
        ),
        (
            {"snapshot": True, "restage": True, "det_phys": False, "noise": True, "det_inf": True},
            L.TRAJECTORY_REPLAY,
        ),
        (
            {"snapshot": False, "restage": True, "det_phys": True, "noise": True, "det_inf": True},
            L.STATISTICAL_REPRODUCTION,
        ),
        (
            {"snapshot": False, "restage": False, "det_phys": True, "noise": True, "det_inf": True},
            L.NOT_REPRODUCED,
        ),
    ],
)
def test_max_reproduction_level(kwargs: dict[str, bool], expected: ReproductionLevel) -> None:
    assert max_reproduction_level(caps(**kwargs)) is expected


def test_cap_level_never_overclaims() -> None:
    logging_only = caps(snapshot=False, restage=True, det_phys=True, noise=True, det_inf=True)
    assert cap_level(L.EXACT_EXECUTION_REPLAY, logging_only) is L.STATISTICAL_REPRODUCTION
    assert cap_level(L.NOT_REPRODUCED, logging_only) is L.NOT_REPRODUCED


def test_operation_support() -> None:
    field_robot = caps(snapshot=False, restage=False, det_phys=False, noise=False, det_inf=False)
    assert not supports_action_replay(field_robot)
    assert not supports_policy_rerun(field_robot)
    restageable = caps(snapshot=False, restage=True, det_phys=False, noise=False, det_inf=False)
    assert supports_policy_rerun(restageable)
