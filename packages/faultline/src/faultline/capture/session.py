"""Capture sessions: observe rollouts and persist failures as capsules (plan section 4.1)."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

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
    Snapshot,
    StepOutput,
)
from faultline.arrays import as_rows, flatten, is_inline
from faultline.capture.join import validate_join
from faultline.schema import (
    Capabilities,
    CapsuleManifest,
    ChannelSpec,
    EnvIdentity,
    InferenceRecord,
    JoinKey,
    Outcome,
    PerturbationSpace,
    PolicyIdentity,
    SourceRef,
    StepRecord,
)
from faultline.store.capsule import CapsuleDraft, LoadedCapsule

SNAPSHOTS = "snapshots"
STOCHASTIC = "stochastic"
OBSERVATIONS = "observations"
ENV_CHANNELS = "env_channels"
POLICY_CHANNELS = "policy_channels"
INITIAL = "initial"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class StackDescription:
    """What capture needs to know about a stack, whoever runs the episode (ADR 0008).

    Identities are callables because they may only be complete once an episode is running, for
    example when they include the seed.
    """

    policy: Callable[[], PolicyIdentity]
    env: Callable[[], EnvIdentity]
    capabilities: Capabilities
    channels: tuple[ChannelSpec, ...] = ()
    perturbation_space: PerturbationSpace | None = None
    snapshot: Callable[[], Snapshot] | None = None
    """Full dynamic state of the running episode, or ``None`` if it cannot be saved."""


def describe_adapters(
    env: EnvAdapter, policy: PolicyAdapter, capabilities: Capabilities | None = None
) -> StackDescription:
    """Describe a Level 2 stack. ``capabilities`` overrides the adapters' declarations, e.g. with
    a measured set."""
    declared = Capabilities(policy=policy.capabilities(), env=env.capabilities())
    return StackDescription(
        policy=policy.identity,
        env=env.identity,
        capabilities=capabilities or declared,
        channels=tuple(sorted([*env.channels(), *policy.channels()], key=lambda c: c.order)),
        perturbation_space=env.perturbation_space(),
        snapshot=env.snapshot if declared.env.snapshot_restore else None,
    )


class CapsuleSink(Protocol):
    """Where finished capsules go; normally a :class:`~faultline.store.index.CapsuleStore`."""

    def add(self, draft: CapsuleDraft, *, actor: str = ...) -> LoadedCapsule: ...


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
        stack: StackDescription,
        oracles: Sequence[FailureOracle],
        *,
        store: CapsuleSink | None,
        failure_source: str = "evaluation",
        runner: str = "faultline.rollout",
        stack_name: str | None = None,
        ring_chunks: int | None = None,
        persist_all: bool = False,
        actor: str = "faultline-capture",
        parent_id: str | None = None,
    ) -> None:
        if ring_chunks is not None and ring_chunks < 1:
            raise ValueError("ring_chunks must be at least 1")
        self.stack, self.oracles = stack, list(oracles)
        self.store = store
        self.failure_source, self.runner, self.actor = failure_source, runner, actor
        self.stack_name = stack_name
        self.ring_chunks = ring_chunks
        self.persist_all = persist_all
        self.parent_id = parent_id
        self.draft: CapsuleDraft | None = None
        """The last episode, if it was flagged. Lets a caller decide before storing it."""
        self.results: list[CaptureResult] = []
        self._context: EpisodeContext | None = None
        self._chunks: deque[_Chunk] = deque(maxlen=ring_chunks)
        self._pending_observation: Observation | None = None

    # ------------------------------------------------------------- observer API
    def on_episode_start(self, context: EpisodeContext) -> None:
        self._context = context
        self._chunks.clear()
        self._pending_observation = context.initial_observation
        for oracle in self.oracles:
            oracle.reset()

    def on_inference(self, key: JoinKey, observation: Observation, output: InferenceOutput) -> None:
        snapshot = None
        if self.stack.snapshot is not None and (self.ring_chunks is not None or not self._chunks):
            snapshot = (
                self._context.initial_snapshot
                if not self._chunks and key.step == 0 and self._context
                else None
            )
            if snapshot is None:
                snapshot = self.stack.snapshot()
        chunk = _Chunk(
            index=key.chunk_index,
            start_step=key.step,
            snapshot=snapshot,
            observation=observation,
            stochastic=output.stochastic_input,
        )
        inline = {k: flatten(v) for k, v in output.channels.items() if is_inline(v)}
        chunk.large_policy_channels = {
            k: np.asarray(v) for k, v in output.channels.items() if not is_inline(v)
        }
        chunk.inference = InferenceRecord(
            key=key,
            timestamp=time.time(),
            stochastic_input_ref=(
                f"{STOCHASTIC}/chunk.{key.chunk_index}"
                if output.stochastic_input is not None
                else None
            ),
            predicted_chunk=tuple(flatten(row) for row in as_rows(output.action_chunk)),
            arrival_delay_steps=output.arrival_delay_steps,
            channels=inline,
        )
        self._chunks.append(chunk)

    def on_step(self, key: JoinKey, action: Array, output: StepOutput) -> None:
        if not self._chunks or self._chunks[-1].index != key.chunk_index:
            # Steps without an inference: a policy-free replay, or a scene settling before the
            # first inference. The step already happened, so only the episode's initial snapshot
            # describes the state before it.
            context = self._context
            snapshot = context.initial_snapshot if context and not self._chunks else None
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
            if not is_inline(value):
                chunk.large_env_channels[f"{name}.{key.step}"] = np.asarray(value)
        chunk.steps.append(
            StepRecord(
                key=key,
                timestamp=time.time(),
                executed_action=flatten(action),
                channels={k: flatten(v) for k, v in output.channels.items() if is_inline(v)},
                perturbation_draws=(
                    flatten(output.perturbation_draws)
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
        self.draft = None
        if verdicts or self.persist_all:
            self.draft = self._draft(success, termination_reason, verdicts)
            if self.store is not None:
                capsule = self.store.add(self.draft, actor=self.actor)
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
    @property
    def start_snapshot(self) -> Mapping[str, Array] | None:
        """Snapshot of the first retained step, if one was taken."""
        if self._chunks:
            return self._chunks[0].snapshot
        return self._context.initial_snapshot if self._context else None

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
        snapshot = self.start_snapshot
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
        manifest = CapsuleManifest(
            faultline_version=__version__,
            captured_at=_now(),
            source=SourceRef(
                eval_id=context.eval_id,
                episode_id=context.episode_id,
                failure_source=self.failure_source,
                runner=self.runner,
                stack=self.stack_name,
            ),
            policy=self.stack.policy(),
            env=self.stack.env(),
            recipe=context.recipe,
            capabilities=self.stack.capabilities,
            channels=self.stack.channels,
            perturbation_space=self.stack.perturbation_space,
            perturbation_point=context.perturbation_point,
            episode=context.episode.model_copy(update={"start_step": start_step}),
            outcome=Outcome(
                success=success,
                oracle=failure.oracle if failure else None,
                failure_mode=failure.failure_mode if failure else None,
                termination_reason=termination_reason,
                episode_length=steps[-1].key.step + 1 if steps else 0,
            ),
            initial_snapshot=f"{SNAPSHOTS}/{INITIAL}" if snapshot is not None else None,
            parent_id=self.parent_id,
        )
        return CapsuleDraft(manifest=manifest, steps=steps, inference=inference, arrays=arrays)
