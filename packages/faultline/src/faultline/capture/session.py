"""Capture sessions: observe rollouts and persist failures as capsules (plan section 4.1)."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faultline import __version__
from faultline.adapters import (
    Array,
    EnvAdapter,
    EpisodeContext,
    FailureOracle,
    InferenceOutput,
    Observation,
    OracleVerdict,
    PolicyAdapter,
    StepOutput,
)
from faultline.capture.join import validate_join
from faultline.schema import (
    Capabilities,
    CapsuleManifest,
    EpisodeInfo,
    InferenceRecord,
    JoinKey,
    Outcome,
    SourceRef,
    StepRecord,
)
from faultline.store.capsule import CapsuleDraft, LoadedCapsule
from faultline.store.index import CapsuleStore

INLINE_LIMIT = 1024
"""Channels with at most this many values are stored inline in records; larger ones as arrays."""

SNAPSHOTS = "snapshots"
STOCHASTIC = "stochastic"
OBSERVATIONS = "observations"
ENV_CHANNELS = "env_channels"
POLICY_CHANNELS = "policy_channels"
INITIAL = "initial"


def _inline(value: Array) -> bool:
    array = np.asarray(value)
    return array.size <= INLINE_LIMIT and array.dtype.kind in "biuf"


def _flat(value: Array) -> tuple[float, ...]:
    return tuple(float(v) for v in np.asarray(value, dtype=np.float64).ravel())


def _rows(chunk: Array) -> NDArray[np.float64]:
    array: NDArray[np.float64] = np.asarray(chunk, dtype=np.float64)
    if array.ndim == 1:
        return array[np.newaxis, :]
    return array


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass
class _Chunk:
    """Everything captured for one inference and the steps it produced."""

    index: int
    start_step: int
    snapshot: Mapping[str, Array] | None
    observation: Observation
    inference: InferenceRecord | None = None
    stochastic: Array | None = None
    large_policy_channels: dict[str, Array] = field(default_factory=dict[str, Array])
    steps: list[StepRecord] = field(default_factory=list[StepRecord])
    large_env_channels: dict[str, Array] = field(default_factory=dict[str, Array])


@dataclass(frozen=True)
class CaptureResult:
    episode_id: str
    success: bool
    termination_reason: str
    verdicts: tuple[OracleVerdict, ...]
    capsule: LoadedCapsule | None


class CaptureSession:
    """A :class:`~faultline.adapters.RolloutObserver` that turns flagged rollouts into capsules.

    Steps are buffered per action chunk. With ``ring_chunks`` set, only the most recent chunks are
    kept, each with a dynamic-state snapshot taken at its start, so long rollouts use bounded
    memory and the capsule starts from the oldest retained snapshot.
    """

    def __init__(
        self,
        env: EnvAdapter,
        policy: PolicyAdapter,
        oracles: Sequence[FailureOracle],
        *,
        store: CapsuleStore | None,
        failure_source: str = "evaluation",
        runner: str = "faultline.rollout",
        ring_chunks: int | None = None,
        persist_all: bool = False,
        actor: str = "faultline-capture",
    ) -> None:
        if ring_chunks is not None and ring_chunks < 1:
            raise ValueError("ring_chunks must be at least 1")
        self.env, self.policy, self.oracles = env, policy, list(oracles)
        self.store = store
        self.failure_source, self.runner, self.actor = failure_source, runner, actor
        self.ring_chunks = ring_chunks
        self.persist_all = persist_all
        self.results: list[CaptureResult] = []
        self._context: EpisodeContext | None = None
        self._chunks: deque[_Chunk] = deque(maxlen=ring_chunks)
        self._pending_observation: Observation | None = None
        self._captures_snapshots = env.capabilities().snapshot_restore

    # ------------------------------------------------------------- observer API
    def on_episode_start(self, context: EpisodeContext) -> None:
        self._context = context
        self._chunks.clear()
        self._pending_observation = context.initial_observation
        for oracle in self.oracles:
            oracle.reset()

    def on_inference(self, key: JoinKey, observation: Observation, output: InferenceOutput) -> None:
        snapshot = None
        if self._captures_snapshots and (self.ring_chunks is not None or not self._chunks):
            snapshot = (
                self._context.initial_snapshot
                if not self._chunks and key.step == 0 and self._context
                else None
            )
            if snapshot is None:
                snapshot = self.env.snapshot()
        chunk = _Chunk(
            index=key.chunk_index,
            start_step=key.step,
            snapshot=snapshot,
            observation=observation,
            stochastic=output.stochastic_input,
        )
        inline = {k: _flat(v) for k, v in output.channels.items() if _inline(v)}
        chunk.large_policy_channels = {
            k: np.asarray(v) for k, v in output.channels.items() if not _inline(v)
        }
        chunk.inference = InferenceRecord(
            key=key,
            timestamp=time.time(),
            stochastic_input_ref=(
                f"{STOCHASTIC}/chunk.{key.chunk_index}"
                if output.stochastic_input is not None
                else None
            ),
            predicted_chunk=tuple(_flat(row) for row in _rows(output.action_chunk)),
            channels=inline,
        )
        self._chunks.append(chunk)

    def on_step(self, key: JoinKey, action: Array, output: StepOutput) -> None:
        if not self._chunks or self._chunks[-1].index != key.chunk_index:
            # Policy-free replay: open a chunk without an inference record.
            snapshot = (
                self.env.snapshot() if self._captures_snapshots and not self._chunks else None
            )
            self._chunks.append(
                _Chunk(
                    index=key.chunk_index,
                    start_step=key.step,
                    snapshot=snapshot,
                    observation=self._pending_observation or output.observation,
                )
            )
        chunk = self._chunks[-1]
        for name, value in output.channels.items():
            if not _inline(value):
                chunk.large_env_channels[f"{name}.{key.step}"] = np.asarray(value)
        chunk.steps.append(
            StepRecord(
                key=key,
                timestamp=time.time(),
                executed_action=_flat(action),
                channels={k: _flat(v) for k, v in output.channels.items() if _inline(v)},
                perturbation_draws=(
                    _flat(output.perturbation_draws)
                    if output.perturbation_draws is not None
                    else ()
                ),
                reward=output.reward,
                done=output.done,
            )
        )
        self._pending_observation = output.observation
        for oracle in self.oracles:
            oracle.observe(key.step, output)

    def on_episode_end(self, episode_id: str, success: bool, termination_reason: str) -> None:
        verdicts = tuple(
            v for o in self.oracles if (v := o.verdict(success, termination_reason)) is not None
        )
        capsule = None
        if (verdicts or self.persist_all) and self.store is not None:
            capsule = self.store.add(
                self._draft(success, termination_reason, verdicts), actor=self.actor
            )
        self.results.append(
            CaptureResult(
                episode_id=episode_id,
                success=success,
                termination_reason=termination_reason,
                verdicts=verdicts,
                capsule=capsule,
            )
        )

    # ------------------------------------------------------------- capsule assembly
    def _draft(
        self, success: bool, termination_reason: str, verdicts: tuple[OracleVerdict, ...]
    ) -> CapsuleDraft:
        context = self._context
        if context is None:
            raise RuntimeError("episode ended before it started")
        chunks = list(self._chunks)
        steps = [s for c in chunks for s in c.steps]
        inference = [c.inference for c in chunks if c.inference is not None]
        validate_join(steps, inference)

        first = chunks[0] if chunks else None
        start_step = first.start_step if first else 0
        snapshot = first.snapshot if first else context.initial_snapshot
        start_observation = first.observation if first else context.initial_observation

        arrays: dict[str, dict[str, NDArray[Any]]] = {}
        if snapshot is not None:
            arrays[SNAPSHOTS] = {f"{INITIAL}.{k}": np.asarray(v) for k, v in snapshot.items()}
        observations = {
            f"{INITIAL}.{k}": np.asarray(v) for k, v in start_observation.arrays.items()
        }
        stochastic: dict[str, NDArray[Any]] = {}
        env_large: dict[str, NDArray[Any]] = {}
        policy_large: dict[str, NDArray[Any]] = {}
        for chunk in chunks:
            if chunk.inference is not None:
                for name, value in chunk.observation.arrays.items():
                    observations[f"chunk.{chunk.index}.{name}"] = np.asarray(value)
            if chunk.stochastic is not None:
                stochastic[f"chunk.{chunk.index}"] = np.asarray(chunk.stochastic)
            env_large.update(chunk.large_env_channels)
            policy_large.update(
                {f"{k}.{chunk.index}": v for k, v in chunk.large_policy_channels.items()}
            )
        for group, values in (
            (OBSERVATIONS, observations),
            (STOCHASTIC, stochastic),
            (ENV_CHANNELS, env_large),
            (POLICY_CHANNELS, policy_large),
        ):
            if values:
                arrays[group] = values

        failure = next((v for v in verdicts if v.is_failure), verdicts[0] if verdicts else None)
        env_identity = self.env.identity()
        manifest = CapsuleManifest(
            faultline_version=__version__,
            captured_at=_now(),
            source=SourceRef(
                eval_id=context.eval_id,
                episode_id=context.spec.episode_id,
                failure_source=self.failure_source,
                runner=self.runner,
            ),
            policy=self.policy.identity(),
            env=env_identity,
            recipe=context.recipe,
            capabilities=Capabilities(
                policy=self.policy.capabilities(), env=self.env.capabilities()
            ),
            channels=tuple(
                sorted([*self.env.channels(), *self.policy.channels()], key=lambda c: c.order)
            ),
            perturbation_space=self.env.perturbation_space(),
            perturbation_point=context.spec.perturbation_point,
            episode=EpisodeInfo(
                seed=context.spec.seed,
                max_steps=context.spec.max_steps,
                initial_state_id=context.spec.initial_state_id,
                start_step=start_step,
            ),
            outcome=Outcome(
                success=success,
                oracle=failure.oracle if failure else None,
                failure_mode=failure.failure_mode if failure else None,
                termination_reason=termination_reason,
                episode_length=steps[-1].key.step + 1 if steps else 0,
            ),
            initial_snapshot=f"{SNAPSHOTS}/{INITIAL}" if snapshot is not None else None,
        )
        return CapsuleDraft(manifest=manifest, steps=steps, inference=inference, arrays=arrays)
