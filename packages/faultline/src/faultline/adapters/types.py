"""Runtime data exchanged between FaultLine and adapters.

These are in-memory types carrying numpy arrays. They are deliberately separate from the
serialised contracts in :mod:`faultline.schema`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from faultline.schema import ConstructionRecipe, EpisodeInfo, PerturbationPoint

Array = NDArray[Any]
Snapshot = Mapping[str, Array]
"""Opaque dynamic-state snapshot: named arrays, restorable by the adapter that produced it."""


@dataclass(frozen=True)
class Observation:
    """What the policy sees at one step."""

    arrays: Mapping[str, Array]
    instruction: str | None = None


@dataclass(frozen=True)
class InferenceOutput:
    """Result of one policy inference call."""

    action_chunk: NDArray[np.floating[Any]]
    """Shape ``(chunk_size, action_dim)``."""
    stochastic_input: Array | None = None
    """The stochastic input actually used (supplied or sampled)."""
    channels: Mapping[str, Array] = field(default_factory=dict[str, Array])
    """Policy-side comparison channels, e.g. processed model input."""
    arrival_delay_steps: int | None = None
    """Set by the rollout loop under async inference; policies leave it unset."""


@dataclass(frozen=True)
class StepOutput:
    """Result of one environment step."""

    observation: Observation
    channels: Mapping[str, Array]
    """Env-side comparison channels after the step, e.g. robot and object state."""
    done: bool = False
    success: bool = False
    reward: float | None = None
    perturbation_draws: Array | None = None
    """Random draws used by per-step perturbations during this step."""
    info: Mapping[str, JsonValue] = field(default_factory=dict[str, JsonValue])


@dataclass(frozen=True)
class EpisodeSpec:
    """A rollout to run."""

    episode_id: str
    seed: int
    initial_state_id: str | None = None
    perturbation_point: PerturbationPoint | None = None
    max_steps: int = 200


@dataclass(frozen=True)
class EpisodeContext:
    """Information reported when an episode starts, by FaultLine's loop or by a recorder."""

    eval_id: str
    episode_id: str
    episode: EpisodeInfo
    recipe: ConstructionRecipe
    initial_observation: Observation
    initial_snapshot: Snapshot | None
    perturbation_point: PerturbationPoint | None = None


@dataclass(frozen=True)
class DemoCopy:
    """One example of training data: a demonstration, and the changes to make to it."""

    demo: int
    """Which demonstration, from 0 to ``count() - 1``."""
    changes: Mapping[str, float | int]
    """Perturbation values, such as ``{"light": 0.4}``. Empty for the unchanged original."""


@dataclass(frozen=True)
class OracleVerdict:
    """An oracle's decision that a rollout is worth keeping."""

    oracle: str
    failure_mode: str | None
    is_failure: bool = True
    """False for interesting-but-successful rollouts such as near-misses."""
