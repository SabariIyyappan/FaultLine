"""Record failures from a test loop you already have (plan section 10, ADR 0008).

The loop keeps control. It tells a :class:`Recorder` when an episode starts, when the policy is
asked for actions, after each environment step, and how the episode ended::

    recorder = Recorder("faultline-store", policy=PolicyIdentity(...), env=EnvIdentity(...))
    with recorder.episode(observation=obs, seed=7) as episode:
        ...
        episode.inference(obs, chunk)
        ...
        episode.step(action, obs)
        ...
        episode.end(success=success)

Failed episodes become capsules. Recording problems are logged and never interrupt the loop.
"""

from __future__ import annotations

import logging
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, cast

import numpy as np

from faultline.adapters import (
    Array,
    EpisodeContext,
    FailureOracle,
    InferenceOutput,
    Observation,
    Snapshot,
    StepOutput,
)
from faultline.capture.session import CaptureSession, StackDescription
from faultline.oracles import TaskOutcomeOracle
from faultline.schema import (
    Capabilities,
    ChannelSpec,
    ConstructionRecipe,
    EnvCapabilities,
    EnvIdentity,
    EpisodeInfo,
    JoinKey,
    PerturbationPoint,
    PerturbationSpace,
    PolicyCapabilities,
    PolicyIdentity,
)
from faultline.stacks import Stack, load_stack
from faultline.store.capsule import CapsuleDraft, LoadedCapsule
from faultline.store.index import CapsuleStore

logger = logging.getLogger("faultline.recorder")

UNRECORDED_RECIPE = ConstructionRecipe(builder="unrecorded", builder_version="0")
"""Placeholder for loops that do not say how their scene is built. No adapter accepts it."""

SnapshotSource = Snapshot | Callable[[], Snapshot]


class RecorderError(RuntimeError):
    """Recording failed. Only raised with ``strict=True``."""


@dataclass
class RecorderStats:
    """What happened to the episodes a recorder was told about."""

    started: int = 0
    finished: int = 0
    capsules: int = 0
    failed_to_record: int = 0
    """Episodes dropped because recording them raised an error."""
    abandoned: int = 0
    """Episodes whose loop crashed or never called ``end``."""


def no_capabilities() -> Capabilities:
    """What identities alone support: evidence to inspect, nothing to replay."""
    return Capabilities(
        policy=PolicyCapabilities(stochastic_input_control=False, deterministic_inference=False),
        env=EnvCapabilities(
            snapshot_restore=False, restageable_initial_condition=False, deterministic_physics=False
        ),
    )


# ---------------------------------------------------------------------------- input conversion
def _array(name: str, value: Any) -> Array:
    """An independent copy, because simulators often reuse their buffers."""
    if hasattr(value, "detach"):  # a torch tensor, possibly on a GPU
        value = value.detach().cpu().numpy()
    array: Array = np.array(value, copy=True)
    if array.dtype.hasobject:
        raise TypeError(f"{name!r} is not an array of numbers or text (type {type(value)})")
    return array


def _arrays(values: Mapping[str, Any] | None) -> dict[str, Array]:
    return {name: _array(name, value) for name, value in (values or {}).items()}


def _flatten_names(value: Mapping[Any, Any], prefix: str = "") -> dict[str, Array]:
    """Flatten nested observations: ``{"agent": {"pos": x}}`` becomes ``{"agent.pos": x}``."""
    flat: dict[str, Array] = {}
    for key, item in value.items():
        name = prefix + re.sub(r"[^A-Za-z0-9._-]", ".", str(key)).strip(".")
        if item is None:
            continue
        entries = (
            _flatten_names(cast("Mapping[Any, Any]", item), f"{name}.")
            if isinstance(item, Mapping)
            else {name: _array(name, item)}
        )
        for entry, array in entries.items():
            if entry in flat:
                raise ValueError(f"two observation entries are both named {entry!r}")
            flat[entry] = array
    return flat


def _observation(value: Any) -> Observation:
    if isinstance(value, Observation):
        return replace(value, arrays=_arrays(value.arrays))
    if value is None:
        return Observation(arrays={})
    if isinstance(value, Mapping):
        return Observation(arrays=_flatten_names(cast("Mapping[Any, Any]", value)))
    return Observation(arrays={"observation": _array("observation", value)})


def _action_chunk(value: Any) -> Array:
    chunk = _array("action_chunk", value)
    if chunk.ndim not in (1, 2) or chunk.size == 0:
        raise ValueError(
            f"action chunk has shape {chunk.shape}, expected (actions, action_dim). "
            "For a batched policy, pass only this episode's actions"
        )
    return chunk


# ---------------------------------------------------------------------------- recorder
class _StoreSink:
    """Opens the store only while writing, so episodes may finish on any thread."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()

    def add(self, draft: CapsuleDraft, *, actor: str = "faultline-recorder") -> LoadedCapsule:
        with self._lock, CapsuleStore(self.root) as store:
            return store.add(draft, actor=actor)


@dataclass(frozen=True)
class _Source:
    """Where a recorder gets everything about the stack that is not in the loop's calls."""

    policy: Callable[[], PolicyIdentity]
    env: Callable[[], EnvIdentity]
    recipe: Callable[[PerturbationPoint | None], ConstructionRecipe]
    capabilities: Capabilities
    channels: tuple[ChannelSpec, ...] = ()
    perturbation_space: PerturbationSpace | None = None
    policy_is_stochastic: bool = True
    stack_name: str | None = None


class Recorder:
    """Turns failed episodes of an existing test loop into capsules.

    Several episodes may be open at once, for example one per parallel environment.
    """

    def __init__(
        self,
        store: str | Path,
        *,
        policy: PolicyIdentity,
        env: EnvIdentity,
        channels: Sequence[ChannelSpec] = (),
        oracles: Callable[[], Sequence[FailureOracle]] | None = None,
        eval_id: str | None = None,
        ring_chunks: int | None = None,
        persist_all: bool = False,
        strict: bool = False,
    ) -> None:
        """Record with identities only. Capsules can be inspected but not replayed.

        ``oracles`` creates the failure rules for one episode; by default every unsuccessful
        episode is a failure. ``ring_chunks`` keeps only the last N inferences in memory.
        ``persist_all`` also saves successes. ``strict`` raises recording errors instead of
        logging them, which is useful while setting up.
        """
        source = _Source(
            policy=lambda: policy,
            env=lambda: env,
            recipe=lambda _: UNRECORDED_RECIPE,
            capabilities=no_capabilities(),
            channels=tuple(sorted(channels, key=lambda c: c.order)),
        )
        self._setup(source, Path(store), oracles, eval_id, ring_chunks, persist_all, strict)

    @classmethod
    def for_stack(
        cls,
        stack: str | Stack,
        store: str | Path,
        *,
        oracles: Callable[[], Sequence[FailureOracle]] | None = None,
        eval_id: str | None = None,
        ring_chunks: int | None = None,
        persist_all: bool = False,
        strict: bool = False,
    ) -> Recorder:
        """Record with the identities, recipe, and capabilities of an installed Level 2 stack.

        A capsule becomes replayable only as far as its own evidence allows: pass ``snapshot`` to
        :meth:`episode`, and ``noise`` and ``channels`` while recording. Capabilities come from the
        stack's last ``faultline adapter check`` in ``store`` if it still applies.

        Pass a :class:`~faultline.stacks.Stack` you already built to avoid loading a model twice.
        """
        from faultline.conformance import report_applies

        loaded = load_stack(stack) if isinstance(stack, str) else stack
        env, policy = loaded.env, loaded.policy
        capabilities = Capabilities(policy=policy.capabilities(), env=env.capabilities())
        with CapsuleStore(Path(store)) as opened:
            report = opened.latest_conformance(loaded.name)
        if report is not None and report_applies(report[1], env, policy):
            capabilities = report[1].measured
        else:
            logger.warning(
                "using declared capabilities for %s; run 'faultline adapter check' to measure them",
                loaded.name,
            )
        source = _Source(
            policy=policy.identity,
            env=env.identity,
            recipe=env.recipe,
            capabilities=capabilities,
            channels=tuple(sorted([*env.channels(), *policy.channels()], key=lambda c: c.order)),
            perturbation_space=env.perturbation_space(),
            policy_is_stochastic=(
                policy.sample_stochastic_input(np.random.default_rng(0)) is not None
            ),
            stack_name=loaded.name,
        )
        recorder = cls.__new__(cls)
        recorder._setup(source, Path(store), oracles, eval_id, ring_chunks, persist_all, strict)
        return recorder

    def _setup(
        self,
        source: _Source,
        store: Path,
        oracles: Callable[[], Sequence[FailureOracle]] | None,
        eval_id: str | None,
        ring_chunks: int | None,
        persist_all: bool,
        strict: bool,
    ) -> None:
        if ring_chunks is not None and ring_chunks < 1:
            raise ValueError("ring_chunks must be at least 1")
        CapsuleStore(store).close()  # a store that cannot be written should fail before the run
        self.source = source
        self.store = store
        self.eval_id = eval_id or f"eval-{uuid.uuid4().hex[:12]}"
        self.strict = strict
        self.stats = RecorderStats()
        self._sink = _StoreSink(store)
        self._oracles = oracles or (lambda: [TaskOutcomeOracle()])
        self._ring_chunks, self._persist_all = ring_chunks, persist_all
        self._lock = threading.Lock()
        self._warned_channels: set[str] = set()

    def episode(
        self,
        *,
        observation: Any = None,
        seed: int | None = None,
        initial_state_id: str | int | None = None,
        max_steps: int | None = None,
        episode_id: str | None = None,
        env: EnvIdentity | None = None,
        recipe: ConstructionRecipe | None = None,
        perturbation_point: PerturbationPoint | None = None,
        snapshot: SnapshotSource | None = None,
    ) -> EpisodeRecorder:
        """Start recording one episode. Call it after the reset and before the first step.

        ``env`` replaces the recorder's environment identity, for loops that cover several tasks.
        ``snapshot`` is the simulator's full state, or a function returning it. Pass a function when
        ``ring_chunks`` is set, because the state is then saved again at every inference.
        """
        with self._lock:
            number = self.stats.started
            self.stats.started += 1
        name = episode_id or f"episode-{number:05d}"
        recording = EpisodeRecorder(self, name)
        recording._start(  # pyright: ignore[reportPrivateUsage]
            observation=observation,
            seed=seed,
            initial_state_id=initial_state_id,
            max_steps=max_steps,
            env=env,
            recipe=recipe,
            perturbation_point=perturbation_point,
            snapshot=snapshot,
        )
        return recording

    # ------------------------------------------------------------- used by EpisodeRecorder
    def count(self, field: str) -> None:
        with self._lock:
            setattr(self.stats, field, getattr(self.stats, field) + 1)

    def new_session(self, stack: StackDescription) -> CaptureSession:
        return CaptureSession(
            stack,
            self._oracles(),
            store=self._sink,
            runner="faultline.recorder",
            stack_name=self.source.stack_name,
            ring_chunks=self._ring_chunks,
            persist_all=self._persist_all,
            actor="faultline-recorder",
        )

    def warn_missing_channels(self, side: str, recorded: Mapping[str, Any]) -> None:
        missing = {c.name for c in self.source.channels if c.side == side} - set(recorded)
        with self._lock:
            new = missing - self._warned_channels
            self._warned_channels |= missing
        if new:
            logger.warning(
                "%s channels %s are declared but were not recorded; a replay cannot be confirmed "
                "without them",
                side,
                sorted(new),
            )


class EpisodeRecorder:
    """Records one episode. Create it with :meth:`Recorder.episode`.

    Use it as a context manager, or call :meth:`end` or :meth:`discard` yourself when several
    episodes are open in one loop.
    """

    def __init__(self, recorder: Recorder, episode_id: str) -> None:
        self.episode_id = episode_id
        self._recorder = recorder
        self._session: CaptureSession | None = None
        self._step = self._seq = 0
        self._chunk = -1
        self._max_steps: int | None = None
        self._has_seed = False
        self._noise_complete = True
        self._done: bool | None = None
        self._closed = False
        self._ended = False

    # ------------------------------------------------------------- loop-facing calls
    def inference(
        self,
        observation: Any,
        action_chunk: Any,
        *,
        noise: Any = None,
        channels: Mapping[str, Any] | None = None,
    ) -> None:
        """The policy was given ``observation`` and predicted ``action_chunk``.

        ``noise`` is the exact random input the policy used, if the loop can see it.
        """
        session = self._open("inference")
        if session is None:
            return
        try:
            output = InferenceOutput(
                action_chunk=_action_chunk(action_chunk),
                stochastic_input=None if noise is None else _array("noise", noise),
                channels=_arrays(channels),
            )
            self._recorder.warn_missing_channels("policy", output.channels)
            self._chunk += 1
            session.on_inference(self._key(), _observation(observation), output)
            self._noise_complete &= noise is not None
        except Exception as error:
            self._drop("inference", error)

    def step(
        self,
        action: Any,
        observation: Any = None,
        *,
        reward: float | None = None,
        done: bool | None = None,
        channels: Mapping[str, Any] | None = None,
        perturbation_draws: Any = None,
    ) -> None:
        """The environment executed ``action`` and returned ``observation``.

        ``done`` says whether the environment itself ended the episode at this step.
        """
        session = self._open("step")
        if session is None:
            return
        try:
            output = StepOutput(
                observation=_observation(observation),
                channels=_arrays(channels),
                done=bool(done),
                reward=None if reward is None else float(reward),
                perturbation_draws=(
                    None
                    if perturbation_draws is None
                    else _array("perturbation_draws", perturbation_draws)
                ),
            )
            self._recorder.warn_missing_channels("env", output.channels)
            self._chunk = max(self._chunk, 0)  # steps before the first inference
            session.on_step(self._key(), _array("action", action), output)
            self._step += 1
            if done is not None:
                self._done = bool(done)
        except Exception as error:
            self._drop("step", error)

    def end(self, success: bool, reason: str | None = None) -> LoadedCapsule | None:
        """The episode finished. Returns the capsule if one was saved.

        ``reason`` names how it ended, such as ``"timeout"`` or ``"dropped_object"``, and becomes the
        failure mode. For replays to match, use the words your environment adapter uses.
        """
        session = self._open("end")
        if session is None:
            return None
        try:
            session.stack = replace(session.stack, capabilities=self._capabilities(session))
            session.on_episode_end(
                self.episode_id, bool(success), reason or self._default_reason(bool(success))
            )
        except Exception as error:
            self._drop("end", error)
            return None
        capsule = session.results[-1].capsule
        self._close()
        self._ended = True
        self._recorder.count("finished")
        if capsule is not None:
            self._recorder.count("capsules")
            logger.info("%s: saved capsule %s", self.episode_id, capsule.capsule_id)
        return capsule

    def discard(self) -> None:
        """Stop recording without saving anything."""
        if not self._closed:
            self._close()
            self._recorder.count("abandoned")

    def __enter__(self) -> EpisodeRecorder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._closed:
            return
        self.discard()
        if exc_type is not None:
            logger.warning(
                "%s: the test loop raised %s; that is not a robot failure, so nothing was saved",
                self.episode_id,
                exc_type.__name__,
            )
            return
        message = f"{self.episode_id}: end(success=...) was never called, so nothing was saved"
        if self._recorder.strict:
            raise RecorderError(message)
        logger.warning(message)

    # ------------------------------------------------------------- internals
    def _start(
        self,
        *,
        observation: Any,
        seed: int | None,
        initial_state_id: str | int | None,
        max_steps: int | None,
        env: EnvIdentity | None,
        recipe: ConstructionRecipe | None,
        perturbation_point: PerturbationPoint | None,
        snapshot: SnapshotSource | None,
    ) -> None:
        source = self._recorder.source
        try:
            episode = EpisodeInfo(
                seed=None if seed is None else int(seed),
                max_steps=None if max_steps is None else int(max_steps),
                initial_state_id=None if initial_state_id is None else str(initial_state_id),
            )
            identity = (env or source.env()).model_copy(
                update={"env_seed": episode.seed, "initial_state_id": episode.initial_state_id}
            )
            take = (lambda: _arrays(snapshot())) if callable(snapshot) else None
            if take is not None:
                initial = take()
            else:
                initial = None if snapshot is None else _arrays(cast("Snapshot", snapshot))
            session = self._recorder.new_session(
                StackDescription(
                    policy=source.policy,
                    env=lambda: identity,
                    capabilities=source.capabilities,
                    channels=source.channels,
                    perturbation_space=source.perturbation_space,
                    snapshot=take,
                )
            )
            session.on_episode_start(
                EpisodeContext(
                    eval_id=self._recorder.eval_id,
                    episode_id=self.episode_id,
                    episode=episode,
                    recipe=recipe or source.recipe(perturbation_point),
                    initial_observation=_observation(observation),
                    initial_snapshot=initial,
                    perturbation_point=perturbation_point,
                )
            )
        except Exception as error:
            self._drop("episode", error)
            return
        self._session = session
        self._max_steps, self._has_seed = episode.max_steps, episode.seed is not None

    def _open(self, call: str) -> CaptureSession | None:
        """The session, or ``None`` if this episode is no longer being recorded."""
        if self._closed:
            if self._ended:
                message = f"{self.episode_id}: {call}() was called after the episode ended"
                if self._recorder.strict:
                    raise RecorderError(message)
                logger.warning(message)
            return None
        return self._session

    def _drop(self, call: str, error: Exception) -> None:
        """Give up on this episode without disturbing the loop."""
        self._close()
        self._recorder.count("failed_to_record")
        message = f"{self.episode_id}: {call}() could not be recorded: {error}"
        if self._recorder.strict:
            raise RecorderError(message) from error
        logger.warning("%s. The episode continues but will not be saved.", message, exc_info=error)

    def _close(self) -> None:
        self._closed = True
        self._session = None  # free the buffered arrays

    def _key(self) -> JoinKey:
        key = JoinKey(
            eval_id=self._recorder.eval_id,
            episode_id=self.episode_id,
            step=self._step,
            chunk_index=self._chunk,
            seq=self._seq,
        )
        self._seq += 1
        return key

    def _default_reason(self, success: bool) -> str:
        """The same words FaultLine's own loop uses, when the recording supports them."""
        if success:
            return "success"
        if self._done:
            return "done"
        out_of_steps = self._max_steps is not None and self._step >= self._max_steps
        return "timeout" if out_of_steps else "failure"

    def _capabilities(self, session: CaptureSession) -> Capabilities:
        """Keep only the capabilities this episode's own evidence can back up."""
        source = self._recorder.source
        known = source.capabilities
        noise = self._noise_complete or not source.policy_is_stochastic
        return known.model_copy(
            update={
                "env": known.env.model_copy(
                    update={
                        "snapshot_restore": known.env.snapshot_restore
                        and session.start_snapshot is not None,
                        "restageable_initial_condition": known.env.restageable_initial_condition
                        and self._has_seed,
                    }
                ),
                "policy": known.policy.model_copy(
                    update={
                        "stochastic_input_control": known.policy.stochastic_input_control and noise
                    }
                ),
            }
        )
