"""Planted bugs for the drift bench: changes with a known cause, applied between capture and rerun.

The list and the layer each bug changes are fixed in ``docs/results/drift-bench-protocol.md``.
Seven bugs are generic wrappers around any stack. Three need the simulator or the model, so an
adapter offers them through :class:`PlantableBugs`; a stack that offers none of them leaves that
bug out of its count.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from faultline.adapters import (
    Array,
    EnvAdapter,
    InferenceOutput,
    Observation,
    PolicyAdapter,
    Snapshot,
    StepOutput,
)
from faultline.schema import ChannelLayer, ChannelSpec
from faultline.stacks import Stack

STATE_LAYERS = frozenset({ChannelLayer.SCENE_STATE, ChannelLayer.ROBOT_OBJECT_STATE})


@runtime_checkable
class PlantableBugs(Protocol):
    """Optional for adapters: plant a bug that needs the simulator's or the model's internals."""

    def plant_bug(self, name: str) -> bool:
        """Apply bug ``name`` and return True, or return False if this adapter cannot."""
        ...


class BugNotApplicableError(Exception):
    """The stack cannot have this bug, for example a soft reset where every reset is the same."""


@dataclass(frozen=True)
class Bug:
    name: str
    description: str
    layers: frozenset[ChannelLayer]
    """The layers where the bug first shows; naming any of them is correct."""


BUGS: tuple[Bug, ...] = (
    Bug(
        "state_normalization",
        "normalization statistics for the state input slightly wrong",
        frozenset({ChannelLayer.MODEL_INPUT}),
    ),
    Bug(
        "image_flip", "camera image flipped in preprocessing", frozenset({ChannelLayer.MODEL_INPUT})
    ),
    Bug(
        "render_resolution",
        "camera rendered at half resolution, then resized back",
        frozenset({ChannelLayer.OBSERVATION}),
    ),
    Bug("sensor_lag", "observation one step stale", frozenset({ChannelLayer.OBSERVATION})),
    Bug("soft_reset", "soft reset instead of hard reset", STATE_LAYERS),
    Bug(
        "noise_seed_ignored",
        "the policy's generator is not seeded as requested",
        frozenset({ChannelLayer.STOCHASTIC_INPUT}),
    ),
    Bug("bfloat16", "inference in bfloat16", frozenset({ChannelLayer.PREDICTED_ACTION})),
    Bug(
        "action_unnormalization",
        "actions unnormalized with slightly wrong statistics",
        frozenset({ChannelLayer.PREDICTED_ACTION}),
    ),
    Bug(
        "chunk_late", "each chunk executed one step late", frozenset({ChannelLayer.EXECUTED_ACTION})
    ),
    Bug("controller_gain", "controller gain changed by 10%", STATE_LAYERS),
)
BY_NAME: Mapping[str, Bug] = {bug.name: bug for bug in BUGS}


def _is_image(value: Any) -> bool:
    array = np.asarray(value)
    return array.dtype == np.uint8 and array.ndim >= 3


def _map_arrays(observation: Observation, change: Callable[[str, Any], Any]) -> Observation:
    return Observation(
        arrays={name: change(name, value) for name, value in observation.arrays.items()},
        instruction=observation.instruction,
    )


# --- policy-side wrappers ----------------------------------------------------------------------


class _PolicyProxy:
    def __init__(self, inner: PolicyAdapter) -> None:
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def identity(self) -> Any:
        return self.inner.identity()

    def capabilities(self) -> Any:
        return self.inner.capabilities()

    def channels(self) -> Sequence[ChannelSpec]:
        return self.inner.channels()

    def reset(self) -> None:
        self.inner.reset()

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array | None:
        return self.inner.sample_stochastic_input(rng)

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        return self.inner.infer(observation, stochastic_input)


class _StateScale(_PolicyProxy):
    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        def scale(name: str, value: Any) -> Any:
            array = np.asarray(value)
            if _is_image(array) or not np.issubdtype(array.dtype, np.floating):
                return value
            return (array * 1.02).astype(array.dtype)

        return self.inner.infer(_map_arrays(observation, scale), stochastic_input)


class _ImageFlip(_PolicyProxy):
    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        def flip(name: str, value: Any) -> Any:
            if not _is_image(value):
                return value
            image: NDArray[np.uint8] = np.asarray(value, dtype=np.uint8)
            return np.ascontiguousarray(image[..., ::-1, :, :])

        return self.inner.infer(_map_arrays(observation, flip), stochastic_input)


class _NoiseSeedIgnored(_PolicyProxy):
    """Seeds its own generator with the wrong value and ignores supplied noise."""

    def reset(self) -> None:
        self.inner.reset()
        self._seed(987_654_321)

    def seed_native(self, seed: int) -> None:
        self._seed(seed + 1_000_000)

    def _seed(self, seed: int) -> None:
        seed_native = getattr(self.inner, "seed_native", None)
        if not callable(seed_native):
            raise BugNotApplicableError("the policy cannot draw its own noise")
        seed_native(seed)

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        return self.inner.infer(observation, None)


class _ActionScale(_PolicyProxy):
    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        output = self.inner.infer(observation, stochastic_input)
        predicted = {
            spec.name
            for spec in self.inner.channels()
            if spec.layer is ChannelLayer.PREDICTED_ACTION
        }
        channels = {
            name: np.asarray(value) * 1.02 if name in predicted else value
            for name, value in output.channels.items()
        }
        return replace(output, action_chunk=output.action_chunk * 1.02, channels=channels)


class _ChunkLate(_PolicyProxy):
    def reset(self) -> None:
        self.inner.reset()
        self._last: NDArray[Any] | None = None

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        output = self.inner.infer(observation, stochastic_input)
        chunk: NDArray[np.float64] = np.asarray(output.action_chunk, dtype=np.float64)
        last = getattr(self, "_last", None)
        shifted: NDArray[np.float64] = np.array(chunk, dtype=np.float64)
        shifted[1:] = chunk[:-1]
        if last is not None:
            shifted[0] = last
        self._last = chunk[-1].copy()
        return replace(output, action_chunk=shifted)


# --- environment-side wrappers -----------------------------------------------------------------


class _EnvProxy:
    def __init__(self, inner: EnvAdapter) -> None:
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _observe(self, observation: Observation) -> Observation:
        return observation

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        return self._observe(self.inner.reset(seed, initial_state_id))

    def restore(self, snapshot: Snapshot) -> Observation:
        return self._observe(self.inner.restore(snapshot))

    def step(self, action: Array, perturbation_draws: Array | None = None) -> StepOutput:
        output = self.inner.step(action, perturbation_draws)
        return replace(output, observation=self._observe(output.observation))


class _RenderResolution(_EnvProxy):
    def _observe(self, observation: Observation) -> Observation:
        def blur(name: str, value: Any) -> Any:
            if not _is_image(value):
                return value
            array: NDArray[np.uint8] = np.asarray(value, dtype=np.uint8)
            small = array[..., ::2, ::2, :]
            big = small.repeat(2, axis=-3).repeat(2, axis=-2)
            return np.ascontiguousarray(big[..., : array.shape[-3], : array.shape[-2], :])

        return _map_arrays(observation, blur)


class _SensorLag(_EnvProxy):
    def _observe(self, observation: Observation) -> Observation:
        previous = getattr(self, "_previous", None)
        self._previous = observation
        return previous if previous is not None else observation

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        self._previous = None
        return super().reset(seed, initial_state_id)

    def restore(self, snapshot: Snapshot) -> Observation:
        self._previous = None
        return super().restore(snapshot)


_POLICY_BUGS: Mapping[str, Callable[[PolicyAdapter], _PolicyProxy]] = {
    "state_normalization": _StateScale,
    "image_flip": _ImageFlip,
    "noise_seed_ignored": _NoiseSeedIgnored,
    "action_unnormalization": _ActionScale,
    "chunk_late": _ChunkLate,
}
_ENV_BUGS: Mapping[str, Callable[[EnvAdapter], _EnvProxy]] = {
    "render_resolution": _RenderResolution,
    "sensor_lag": _SensorLag,
}


def plant(stack: Stack, name: str) -> Stack:
    """A copy of ``stack`` with bug ``name``. Adapter-specific bugs change the adapters in place."""
    if name not in BY_NAME:
        raise KeyError(f"unknown bug {name!r}; known: {', '.join(BY_NAME)}")
    if name in _POLICY_BUGS:
        if name == "noise_seed_ignored" and not callable(
            getattr(stack.policy, "seed_native", None)
        ):
            raise BugNotApplicableError("the policy cannot draw its own noise")
        policy: Any = _POLICY_BUGS[name](stack.policy)
        return replace(stack, policy=policy)
    if name in _ENV_BUGS:
        env: Any = _ENV_BUGS[name](stack.env)
        return replace(stack, env=env)
    for adapter in (stack.env, stack.policy):
        if isinstance(adapter, PlantableBugs) and adapter.plant_bug(name):
            return stack
    raise BugNotApplicableError(f"{stack.name} cannot plant {name}")
