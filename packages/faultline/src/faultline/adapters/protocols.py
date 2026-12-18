"""Adapter contracts (plan section 12.2).

FaultLine's core talks to every policy, environment, runner, and backend only through these
protocols. First-party adapters receive no private APIs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from faultline.adapters.types import (
    Array,
    EpisodeContext,
    EpisodeSpec,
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
)


@runtime_checkable
class PolicyAdapter(Protocol):
    """A policy that maps observations to action chunks."""

    def identity(self) -> PolicyIdentity: ...

    def capabilities(self) -> PolicyCapabilities: ...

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

    def identity(self) -> EnvIdentity: ...

    def capabilities(self) -> EnvCapabilities: ...

    def channels(self) -> Sequence[ChannelSpec]:
        """Env-side comparison channels emitted in :attr:`StepOutput.channels`."""
        ...

    def perturbation_space(self) -> PerturbationSpace | None: ...

    def recipe(self, point: PerturbationPoint | None) -> ConstructionRecipe:
        """Construction recipe for the nominal scene with ``point`` applied."""
        ...

    def build(self, recipe: ConstructionRecipe) -> None:
        """(Re)build the simulator model from ``recipe``."""
        ...

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation: ...

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        """Advance one step. If ``perturbation_draws`` is given it must be used verbatim."""
        ...

    def snapshot(self) -> Snapshot:
        """Full dynamic state. Only valid if ``capabilities().snapshot_restore``."""
        ...

    def restore(self, snapshot: Snapshot) -> Observation:
        """Restore a snapshot taken from a model built with the same recipe."""
        ...

    def close(self) -> None: ...


class RolloutObserver(Protocol):
    """Lifecycle callbacks a runner invokes; implemented by FaultLine's capture session."""

    def on_episode_start(self, context: EpisodeContext) -> None: ...

    def on_inference(
        self, key: JoinKey, observation: Observation, output: InferenceOutput
    ) -> None: ...

    def on_step(self, key: JoinKey, action: Array, output: StepOutput) -> None: ...

    def on_episode_end(self, episode_id: str, success: bool, termination_reason: str) -> None: ...


class RunnerAdapter(Protocol):
    """An evaluation runner FaultLine attaches to instead of owning the loop."""

    name: str

    def run(self, episodes: Iterable[EpisodeSpec], observer: RolloutObserver) -> None: ...


class FailureOracle(Protocol):
    """Decides whether a rollout is a failure or an interesting event."""

    name: str

    def reset(self) -> None: ...

    def observe(self, step: int, output: StepOutput) -> None: ...

    def verdict(self, success: bool, termination_reason: str) -> OracleVerdict | None: ...


class FailureSource(Protocol):
    """Produces candidate rollouts: discovery search, external tools, logs, bug reports."""

    name: str

    def candidates(self) -> Iterable[EpisodeSpec]: ...


class RepairBackend(Protocol):
    """Exports repair data and trains a repaired checkpoint."""

    name: str

    def build_dataset(self, capsule_dirs: Sequence[Path], out_dir: Path) -> Path: ...

    def train(self, dataset: Path, base: PolicyIdentity, out_dir: Path) -> PolicyIdentity: ...


class Tracker(Protocol):
    """Backend-neutral experiment tracking (W&B, MLflow, internal)."""

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None: ...

    def log_artifact(self, path: Path, name: str) -> None: ...

    def close(self) -> None: ...


class ArtifactStore(Protocol):
    """Backend-neutral storage for large artifacts (local disk, S3, GCS, internal)."""

    def put(self, local_path: Path, key: str) -> str: ...

    def get(self, key: str, destination: Path) -> Path: ...

    def exists(self, key: str) -> bool: ...
