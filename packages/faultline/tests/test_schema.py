from __future__ import annotations

import pytest
from pydantic import ValidationError

from faultline.schema import (
    AxisKind,
    CapsuleManifest,
    LifecycleState,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
    ReproductionLevel,
    can_transition,
)


def test_manifest_round_trips_through_json(manifest: CapsuleManifest) -> None:
    restored = CapsuleManifest.model_validate_json(manifest.model_dump_json())
    assert restored == manifest


def test_manifest_rejects_unknown_fields(manifest: CapsuleManifest) -> None:
    data = manifest.model_dump(mode="json")
    data["surprise"] = 1
    with pytest.raises(ValidationError):
        CapsuleManifest.model_validate(data)


def test_manifest_is_immutable(manifest: CapsuleManifest) -> None:
    with pytest.raises(ValidationError):
        manifest.faultline_version = "9"  # type: ignore[misc]


def test_numeric_axis_requires_nominal_within_bounds() -> None:
    with pytest.raises(ValidationError):
        PerturbationAxis(name="x", kind=AxisKind.CONTINUOUS, low=0, high=1, nominal=2)


def test_categorical_axis_requires_choices() -> None:
    with pytest.raises(ValidationError):
        PerturbationAxis(name="x", kind=AxisKind.CATEGORICAL, nominal="a")


def test_space_rejects_duplicate_axes() -> None:
    axis = PerturbationAxis(name="x", kind=AxisKind.CONTINUOUS, low=0, high=1, nominal=0)
    with pytest.raises(ValidationError):
        PerturbationSpace(name="s", version="1", axes=(axis, axis))


def test_space_validates_points(space: PerturbationSpace) -> None:
    space.validate_point(PerturbationPoint(values={"camera_yaw": 9.5, "light": "dim"}))
    with pytest.raises(ValueError, match="out of bounds"):
        space.validate_point(PerturbationPoint(values={"camera_yaw": 11.0}))
    with pytest.raises(ValueError, match="unknown"):
        space.validate_point(PerturbationPoint(values={"missing": 1.0}))
    assert space.nominal_point().values == {"camera_yaw": 0, "light": "normal"}


def test_discrete_axis_rejects_fractions() -> None:
    axis = PerturbationAxis(name="n", kind=AxisKind.DISCRETE, low=0, high=5, nominal=1)
    assert axis.contains(3)
    assert not axis.contains(2.5)


def test_reproduction_levels_are_ordered() -> None:
    exact = ReproductionLevel.EXACT_EXECUTION_REPLAY
    stat = ReproductionLevel.STATISTICAL_REPRODUCTION
    assert exact.rank < stat.rank
    assert exact.weaker_of(stat) is stat
    assert stat.weaker_of(exact) is stat


def test_lifecycle_transitions() -> None:
    assert can_transition(LifecycleState.CANDIDATE, LifecycleState.VALIDATED)
    assert can_transition(LifecycleState.VERIFIED, LifecycleState.REGRESSED)
    assert not can_transition(LifecycleState.CANDIDATE, LifecycleState.PROMOTED)
    assert not can_transition(LifecycleState.REJECTED, LifecycleState.VALIDATED)
