"""Adapter contracts.

FaultLine's core talks to every policy, environment, runner, and backend only through these
protocols. First-party adapters receive no private APIs.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from faultline.adapters.types import (
    Array,
    DemoCopy,
    EpisodeContext,
    InferenceOutput,
    Observation,
    OracleVerdict,
    Snapshot,
    StepOutput,
)
from faultline.schema import (
    ChannelSpec,
    ConstructionRecipe,
    EnvCapabilities,
    EnvIdentity,
    JoinKey,
    PerturbationPoint,
    PerturbationSpace,
    PolicyCapabilities,
    PolicyIdentity,
    RepairPlan,
)


@runtime_checkable
class PolicyAdapter(Protocol):
    """A policy that maps observations to action chunks."""

    def identity(self) -> PolicyIdentity:
        """Which policy this is: checkpoint, version, device. Must not change between calls."""
        ...

    def capabilities(self) -> PolicyCapabilities:
        """What the policy supports. `faultline adapter check` measures whether it is true."""
        ...

    def channels(self) -> Sequence[ChannelSpec]:
        """Policy-side comparison channels emitted in :attr:`InferenceOutput.channels`."""
        ...

    def reset(self) -> None:
        """Clear any per-episode internal state."""
        ...

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array | None:
        """Draw a fresh stochastic input, or ``None`` if the policy is deterministic."""
        ...

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        """Predict an action chunk. If ``stochastic_input`` is given it must be used verbatim."""
        ...


@runtime_checkable
class EnvAdapter(Protocol):
    """A simulator or robot environment."""

    def identity(self) -> EnvIdentity:
        """Which benchmark, task, and versions these are. Must not change between calls."""
        ...

    def capabilities(self) -> EnvCapabilities:
        """What the environment supports. `faultline adapter check` measures whether it is true."""
        ...

    def channels(self) -> Sequence[ChannelSpec]:
        """Env-side comparison channels emitted in :attr:`StepOutput.channels`."""
        ...

    def perturbation_space(self) -> PerturbationSpace | None:
        """The settings FaultLine may change, or ``None`` if there are none."""
        ...

    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        """Construction recipe for the nominal scene with ``point`` applied."""
        ...

    def build(self, recipe: ConstructionRecipe) -> None:
        """(Re)build the simulator model from ``recipe``.

        Must also work after :meth:`close`, which is how FaultLine asks for a new scene.
        """
        ...

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        """Start an episode. The same arguments must always give the same start."""
        ...

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        """Advance one step. If ``perturbation_draws`` is given it must be used verbatim."""
        ...

    def snapshot(self) -> Snapshot:
        """Full dynamic state. Only valid if ``capabilities().snapshot_restore``."""
        ...

    def restore(self, snapshot: Snapshot) -> Observation:
        """Restore a snapshot taken from a model built with the same recipe."""
        ...

    def close(self) -> None:
        """Free the simulator. ``build`` must work again afterwards."""
        ...


class RolloutObserver(Protocol):
    """Lifecycle callbacks a test loop invokes; implemented by FaultLine's capture session."""

    def on_episode_start(self, context: EpisodeContext) -> None: ...

    def on_inference(
        self, key: JoinKey, observation: Observation, output: InferenceOutput
    ) -> None: ...

    def on_step(self, key: JoinKey, action: Array, output: StepOutput) -> None: ...

    def on_episode_end(self, episode_id: str, success: bool, termination_reason: str) -> None: ...


class FailureOracle(Protocol):
    """Decides whether a rollout is a failure or an interesting event."""

    name: str

    def reset(self) -> None:
        """Forget the last episode."""
        ...

    def observe(self, step: int, output: StepOutput) -> None:
        """Look at one step."""
        ...

    def verdict(self, success: bool, termination_reason: str) -> OracleVerdict | None:
        """Decide at the end of the episode. ``None`` means nothing worth keeping."""
        ...


class Demonstrations(Protocol):
    """A team's recordings of the task done correctly, for training data (ADR 0018).

    FaultLine chooses which ones to copy and what to change. The stack knows how to read, change, and
    write them, in whatever format its trainer uses.
    """

    source: str
    """Where they come from, such as a dataset name or path."""
    revision: str | None
    """The exact version of the source, if it has one."""

    def count(self) -> int:
        """How many demonstrations there are."""
        ...

    def write(self, copies: Sequence[DemoCopy], out_dir: Path) -> None:
        """Write one training example per copy. The recorded actions must stay correct."""
        ...


class RepairBackend(Protocol):
    """Optional: starts a trainer for `faultline repair train` (ADR 0018)."""

    def train(self, plan: RepairPlan, data_dir: Path, out_dir: Path) -> Path:
        """Train on data from `faultline repair prepare` and return the new checkpoint's directory."""
        ...
