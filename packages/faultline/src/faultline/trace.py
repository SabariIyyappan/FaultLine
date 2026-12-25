"""In-memory record of one rollout, loadable from a capsule or recorded live.

Traces make original capsules and replays directly comparable, channel by channel.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faultline.adapters import (
    Array,
    EpisodeContext,
    FailureOracle,
    InferenceOutput,
    Observation,
    OracleVerdict,
    StepOutput,
)
from faultline.arrays import as_rows, flatten, is_inline
from faultline.capture.session import (
    ENV_CHANNELS,
    OBSERVATIONS,
    POLICY_CHANNELS,
    STOCHASTIC,
)
from faultline.schema import ConstructionRecipe, InferenceRecord, JoinKey, StepRecord
from faultline.store.capsule import LoadedCapsule


@dataclass
class Trace:
    """Steps, inferences, large channel values, and outcome of one rollout."""

    steps: list[StepRecord] = field(default_factory=list[StepRecord])
    inference: list[InferenceRecord] = field(default_factory=list[InferenceRecord])
    env_arrays: dict[str, NDArray[Any]] = field(default_factory=dict[str, NDArray[Any]])
    """Large env channels keyed ``"<channel>.<step>"``."""
    policy_arrays: dict[str, NDArray[Any]] = field(default_factory=dict[str, NDArray[Any]])
    """Large policy channels keyed ``"<channel>.<chunk>"``."""
    stochastic: dict[int, NDArray[Any]] = field(default_factory=dict[int, NDArray[Any]])
    """Stochastic input by chunk index."""
    observations: dict[int, Observation] = field(default_factory=dict[int, Observation])
    """Observation fed to the policy, by chunk index (live traces only)."""
    success: bool = False
    termination_reason: str = ""
    verdicts: tuple[OracleVerdict, ...] = ()
    """What the oracles that judged this rollout said. Without one, the termination reason is
    the failure mode."""
    recipe: ConstructionRecipe | None = None
    initial_snapshot: dict[str, NDArray[Any]] | None = None

    @property
    def failure_mode(self) -> str | None:
        if self.success:
            return None
        named = (v.failure_mode for v in self.verdicts if v.is_failure and v.failure_mode)
        return next(named, self.termination_reason)

    def env_channel(self, index: int, name: str) -> NDArray[np.float64] | None:
        """Value of env channel ``name`` at the ``index``-th recorded step."""
        record = self.steps[index]
        if name in record.channels:
            return np.asarray(record.channels[name], dtype=np.float64)
        large = self.env_arrays.get(f"{name}.{record.key.step}")
        return None if large is None else np.asarray(large, dtype=np.float64)

    def policy_channel(self, index: int, name: str) -> NDArray[np.float64] | None:
        """Value of policy channel ``name`` at the ``index``-th recorded inference."""
        record = self.inference[index]
        if name in record.channels:
            return np.asarray(record.channels[name], dtype=np.float64)
        large = self.policy_arrays.get(f"{name}.{record.key.chunk_index}")
        return None if large is None else np.asarray(large, dtype=np.float64)

    @classmethod
    def from_capsule(cls, capsule: LoadedCapsule) -> Trace:
        groups = set(capsule.array_groups())
        stochastic = capsule.arrays(STOCHASTIC) if STOCHASTIC in groups else {}
        outcome = capsule.manifest.outcome
        observations: dict[int, dict[str, NDArray[Any]]] = {}
        if OBSERVATIONS in groups:
            for name, value in capsule.arrays(OBSERVATIONS).items():
                kind, _, rest = name.partition(".")
                if kind != "chunk":
                    continue
                index, _, key = rest.partition(".")
                observations.setdefault(int(index), {})[key] = value
        return cls(
            steps=capsule.steps(),
            inference=capsule.inference(),
            env_arrays=capsule.arrays(ENV_CHANNELS) if ENV_CHANNELS in groups else {},
            policy_arrays=capsule.arrays(POLICY_CHANNELS) if POLICY_CHANNELS in groups else {},
            stochastic={int(name.split(".")[1]): value for name, value in stochastic.items()},
            observations={i: Observation(arrays=a) for i, a in observations.items()},
            success=outcome.success,
            termination_reason=outcome.termination_reason or "",
            recipe=capsule.manifest.recipe,
        )


class TraceRecorder:
    """Rollout observer that records a :class:`Trace` in memory."""

    def __init__(self, oracles: Sequence[FailureOracle] = ()) -> None:
        self.trace = Trace()
        self._oracles = tuple(oracles)

    def on_episode_start(self, context: EpisodeContext) -> None:
        for oracle in self._oracles:
            oracle.reset()
        snapshot = context.initial_snapshot
        self.trace = Trace(
            recipe=context.recipe,
            initial_snapshot=dict(snapshot) if snapshot is not None else None,
        )

    def on_inference(self, key: JoinKey, observation: Observation, output: InferenceOutput) -> None:
        trace = self.trace
        trace.observations[key.chunk_index] = observation
        if output.stochastic_input is not None:
            trace.stochastic[key.chunk_index] = np.asarray(output.stochastic_input)
        for name, value in output.channels.items():
            if not is_inline(value):
                trace.policy_arrays[f"{name}.{key.chunk_index}"] = np.asarray(value)
        trace.inference.append(
            InferenceRecord(
                key=key,
                predicted_chunk=tuple(flatten(row) for row in as_rows(output.action_chunk)),
                arrival_delay_steps=output.arrival_delay_steps,
                channels={k: flatten(v) for k, v in output.channels.items() if is_inline(v)},
            )
        )

    def on_step(self, key: JoinKey, action: Array, output: StepOutput) -> None:
        for oracle in self._oracles:
            oracle.observe(key.step, output)
        for name, value in output.channels.items():
            if not is_inline(value):
                self.trace.env_arrays[f"{name}.{key.step}"] = np.asarray(value)
        self.trace.steps.append(
            StepRecord(
                key=key,
                executed_action=flatten(action),
                channels={k: flatten(v) for k, v in output.channels.items() if is_inline(v)},
                perturbation_draws=(
                    flatten(output.perturbation_draws)
                    if output.perturbation_draws is not None
                    else ()
                ),
                done=output.done,
            )
        )

    def on_episode_end(self, episode_id: str, success: bool, termination_reason: str) -> None:
        self.trace.success = success
        self.trace.termination_reason = termination_reason
        verdicts = (o.verdict(success, termination_reason) for o in self._oracles)
        self.trace.verdicts = tuple(v for v in verdicts if v is not None)
