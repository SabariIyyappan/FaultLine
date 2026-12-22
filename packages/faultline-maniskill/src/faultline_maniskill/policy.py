"""Policy adapter: a PPO policy for PushCube, trained with `faultline_maniskill.train`.

The policy is a Gaussian: action = mean(observation) + std * noise. The noise is FaultLine's
stochastic input, one standard-normal vector per step, so a capsule can repeat the exact actions.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import suppress
from functools import cached_property
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from faultline.adapters import Array, InferenceOutput, Observation
from faultline.schema import (
    ActionChunkConfig,
    ChannelLayer,
    ChannelSpec,
    PolicyCapabilities,
    PolicyIdentity,
)
from faultline_maniskill import ACTION_DIM, OBS_DIM, __version__

CHECKPOINT = Path(__file__).parent / "checkpoints" / "pushcube_ppo.pt"
HIDDEN = 256


def make_actor() -> Any:
    """The actor network. The trainer builds the same one, so checkpoints load here."""
    from torch import nn

    return nn.Sequential(
        nn.Linear(OBS_DIM, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, ACTION_DIM),
    )


class PpoPolicy:
    def __init__(self, checkpoint: Path = CHECKPOINT) -> None:
        self.checkpoint = checkpoint
        self._native: Any = None

    @cached_property
    def _device(self) -> str:
        chosen = os.environ.get("FAULTLINE_POLICY_DEVICE")
        if chosen:
            return chosen
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @cached_property
    def _model(self) -> tuple[Any, Any]:
        import torch

        saved = torch.load(self.checkpoint, map_location=self._device, weights_only=True)
        actor = make_actor().to(self._device).eval()
        actor.load_state_dict(saved["actor_mean"])
        return actor, saved["actor_logstd"].to(self._device)

    def identity(self) -> PolicyIdentity:
        digest = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        versions = {"faultline-maniskill": __version__}
        for name in ("torch", "numpy"):
            with suppress(PackageNotFoundError):
                versions[name] = version(name)
        return PolicyIdentity(
            name="ppo-pushcube",
            checkpoint=self.checkpoint.name,
            revision=digest[:16],  # the weights' own hash: the file ships with this package
            config={"hidden": HIDDEN, "noise": "standard normal, one vector per step"},
            action_chunk=ActionChunkConfig(chunk_size=1, n_action_steps=1),
            versions=versions,
            runtime={"device": self._device},
        )

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            stochastic_input_control=True,
            deterministic_inference=True,
            exposes_model_input=True,
        )

    def channels(self) -> list[ChannelSpec]:
        return [
            ChannelSpec(
                name="model_input",
                order=10,
                side="policy",
                layer=ChannelLayer.MODEL_INPUT,
                default_tolerance=1e-6,
            ),
            ChannelSpec(
                name="predicted_action",
                order=11,
                side="policy",
                layer=ChannelLayer.PREDICTED_ACTION,
                default_tolerance=1e-5,
            ),
        ]

    def reset(self) -> None:
        self._native = None

    def seed_native(self, seed: int) -> None:
        """Seed torch's generator on the policy's device, as a team without FaultLine would."""
        import torch

        self._native = torch.Generator(device=self._device).manual_seed(seed)

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array:
        # Values a float32 network uses exactly, so the capsule holds what the network saw.
        return rng.standard_normal((1, ACTION_DIM)).astype(np.float32).astype(np.float64)

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        import torch

        actor, logstd = self._model
        state = torch.as_tensor(
            np.asarray(observation.arrays["state"], dtype=np.float32), device=self._device
        )
        if stochastic_input is not None:
            noise = torch.as_tensor(
                np.asarray(stochastic_input, dtype=np.float32).reshape(1, ACTION_DIM),
                device=self._device,
            )
        elif self._native is not None:
            noise = torch.randn(
                (1, ACTION_DIM), generator=self._native, device=self._device, dtype=torch.float32
            )
        else:
            raise ValueError("this policy needs its noise, or a seed for its own generator")
        with torch.no_grad():
            mean = actor(state[None])
            action = (mean + logstd.exp() * noise).clamp(-1.0, 1.0)
        drawn = (
            np.asarray(stochastic_input, dtype=np.float64)
            if stochastic_input is not None
            else noise.cpu().numpy().astype(np.float64)
        )
        chunk = action.cpu().numpy().astype(np.float64)
        return InferenceOutput(
            action_chunk=chunk,
            stochastic_input=drawn,
            channels={
                "model_input": state.cpu().numpy().astype(np.float64),
                "predicted_action": chunk.ravel(),
            },
        )
