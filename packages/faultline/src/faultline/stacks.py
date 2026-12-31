"""Discover robot stacks installed as plugins.

An adapter package registers a factory under the ``faultline.stacks`` entry-point group::

    [project.entry-points."faultline.stacks"]
    my-stack = "my_package.stack:make_stack"

The factory returns a :class:`Stack`. This is how the CLI works with any stack, including
proprietary ones, without the core importing them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import entry_points

from faultline.adapters import (
    Demonstrations,
    EnvAdapter,
    FailureOracle,
    PolicyAdapter,
    RepairBackend,
)
from faultline.oracles import TaskOutcomeOracle

ENTRY_POINT_GROUP = "faultline.stacks"


def _default_oracles() -> list[FailureOracle]:
    return [TaskOutcomeOracle()]


@dataclass
class Stack:
    """A ready-to-run combination of environment, policy, and oracles."""

    name: str
    """The name used with ``--stack``."""
    env: EnvAdapter
    """Your simulator."""
    policy: PolicyAdapter
    """Your model."""
    oracles: list[FailureOracle] = field(default_factory=_default_oracles)
    """What counts as a failure. The first one that flags an episode names it."""
    max_steps: int = 200
    """Step budget of an episode."""
    initial_state_ids: Sequence[str] = ()
    """Fixed starting scenes, if your benchmark has them."""
    demonstrations: Demonstrations | None = None
    """Recordings that `faultline repair prepare` turns into training data."""
    repair: RepairBackend | None = None
    """Optional: how to start a trainer from `faultline repair train`."""

    def close(self) -> None:
        self.env.close()


StackFactory = Callable[[], Stack]


def available_stacks() -> list[str]:
    return sorted(ep.name for ep in entry_points(group=ENTRY_POINT_GROUP))


def load_stack(name: str) -> Stack:
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name == name:
            factory: StackFactory = ep.load()
            return factory()
    known = ", ".join(available_stacks()) or "none installed"
    raise KeyError(f"unknown stack {name!r} (available: {known})")
