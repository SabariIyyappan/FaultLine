"""Typed perturbation space (plan section 8.1)."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from faultline.schema._base import Contract

PerturbationValue = float | int | str


class AxisKind(str, Enum):
    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    CATEGORICAL = "categorical"


class PerturbationAxis(Contract):
    """One bounded, typed dimension along which a scene can be perturbed."""

    name: str = Field(description="Name used with `--perturb`.")
    kind: AxisKind = Field(description="Continuous, discrete (whole numbers), or categorical.")
    units: str | None = Field(default=None, description="Unit of the value, for display.")
    low: float | None = Field(default=None, description="Smallest value, for numbers.")
    high: float | None = Field(default=None, description="Largest value, for numbers.")
    choices: tuple[str, ...] | None = Field(
        default=None, description="Allowed values, for a categorical axis."
    )
    nominal: PerturbationValue = Field(description="The value in the normal, unchanged scene.")

    @model_validator(mode="after")
    def _check_bounds(self) -> PerturbationAxis:
        if self.kind is AxisKind.CATEGORICAL:
            if not self.choices:
                raise ValueError(f"categorical axis {self.name!r} needs choices")
            if self.nominal not in self.choices:
                raise ValueError(f"nominal of {self.name!r} must be one of its choices")
        else:
            if self.low is None or self.high is None or self.low > self.high:
                raise ValueError(f"numeric axis {self.name!r} needs low <= high")
            if not isinstance(self.nominal, (int, float)) or not (
                self.low <= self.nominal <= self.high
            ):
                raise ValueError(f"nominal of {self.name!r} must lie within [low, high]")
        return self

    def contains(self, value: PerturbationValue) -> bool:
        if self.kind is AxisKind.CATEGORICAL:
            return isinstance(value, str) and self.choices is not None and value in self.choices
        if isinstance(value, str) or self.low is None or self.high is None:
            return False
        if self.kind is AxisKind.DISCRETE and not float(value).is_integer():
            return False
        return self.low <= value <= self.high


class PerturbationSpace(Contract):
    """A named, versioned set of perturbation axes."""

    name: str
    version: str
    axes: tuple[PerturbationAxis, ...]

    @model_validator(mode="after")
    def _unique_axes(self) -> PerturbationSpace:
        names = [axis.name for axis in self.axes]
        if len(names) != len(set(names)):
            raise ValueError("perturbation axis names must be unique")
        return self

    def axis(self, name: str) -> PerturbationAxis:
        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(name)

    def nominal_point(self) -> PerturbationPoint:
        return PerturbationPoint(values={axis.name: axis.nominal for axis in self.axes})

    def validate_point(self, point: PerturbationPoint) -> None:
        """Raise ``ValueError`` if ``point`` is not a valid point of this space."""
        for name, value in point.values.items():
            try:
                axis = self.axis(name)
            except KeyError:
                raise ValueError(f"unknown perturbation axis {name!r}") from None
            if not axis.contains(value):
                raise ValueError(f"value {value!r} is out of bounds for axis {name!r}")


class PerturbationPoint(Contract):
    """A concrete setting of (a subset of) a perturbation space's axes."""

    values: dict[str, PerturbationValue] = Field(default_factory=dict)
