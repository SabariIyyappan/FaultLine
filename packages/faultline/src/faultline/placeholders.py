"""Stand-ins for the part of a stack that is not connected yet."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from faultline.adapters import Array, InferenceOutput, Observation
from faultline.schema import (
    ActionChunkConfig,
    ChannelSpec,
    PolicyCapabilities,
    PolicyIdentity,
)


class RandomPolicy:
    """Uniformly random actions, whatever the observation looks like.

    Lets you check an environment adapter before the model is connected.
    """

    def __init__(self, low: Sequence[float], high: Sequence[float], repeat: int = 4) -> None:
        """``low`` and ``high`` bound each action value. Each action is held for ``repeat`` steps."""
        self._low = np.asarray(low, dtype=np.float64)
        self._high = np.asarray(high, dtype=np.float64)
        if self._low.ndim != 1 or self._low.shape != self._high.shape or repeat < 1:
            raise ValueError("low and high must be lists of the same length, and repeat at least 1")
        self._repeat = repeat

    def identity(self) -> PolicyIdentity:
        return PolicyIdentity(
            name="random-placeholder",
            checkpoint="none",
            config={"low": self._low.tolist(), "high": self._high.tolist()},
            action_chunk=ActionChunkConfig(chunk_size=self._repeat, n_action_steps=self._repeat),
        )

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(stochastic_input_control=True, deterministic_inference=True)

    def channels(self) -> Sequence[ChannelSpec]:
        return []

    def reset(self) -> None:
        pass

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array:
        return rng.uniform(size=self._low.shape)

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        fraction = 0.5 if stochastic_input is None else np.asarray(stochastic_input)
        action = self._low + (self._high - self._low) * fraction
        return InferenceOutput(
            action_chunk=np.ones((self._repeat, 1)) * action, stochastic_input=stochastic_input
        )
