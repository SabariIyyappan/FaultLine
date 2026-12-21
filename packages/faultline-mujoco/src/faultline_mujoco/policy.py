"""PolicyAdapter: a vision-based, chunked, stochastic scripted policy.

It perceives the block only through the camera image, using the *nominal* camera calibration.
Camera and lighting perturbations therefore cause genuine perception failures.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from faultline.adapters import Array, InferenceOutput, Observation
from faultline.schema import (
    ActionChunkConfig,
    ChannelLayer,
    ChannelSpec,
    PolicyCapabilities,
    PolicyIdentity,
)
from faultline_mujoco import __version__
from faultline_mujoco.scene import CONTROL_DT, IMAGE_SIZE, MAX_SPEED, meters_per_pixel

CHUNK_SIZE = 8
N_ACTION_STEPS = 4
NOISE_SCALE = 0.25
STANDOFF = 0.065


def _box_blur(image: NDArray[np.float64]) -> NDArray[np.float64]:
    """3x3 mean filter per channel: the policy's only denoising step."""
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
    height, width = image.shape[:2]
    total = np.zeros_like(image)
    for dy in range(3):
        for dx in range(3):
            total += padded[dy : dy + height, dx : dx + width]
    return total / 9.0


class ToyVisionPolicy:
    def __init__(self, noise_scale: float = NOISE_SCALE) -> None:
        self.noise_scale = noise_scale
        self._native: np.random.Generator | None = None
        self._scale = meters_per_pixel()

    def identity(self) -> PolicyIdentity:
        return PolicyIdentity(
            name="toy-vision-pusher",
            checkpoint=f"faultline-mujoco@{__version__}",
            revision=__version__,
            config={"noise_scale": self.noise_scale, "standoff": STANDOFF},
            processor_revision="segment-red-v1",
            action_chunk=ActionChunkConfig(chunk_size=CHUNK_SIZE, n_action_steps=N_ACTION_STEPS),
            versions={"numpy": np.__version__},
        )

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            stochastic_input_control=True, deterministic_inference=True, exposes_model_input=True
        )

    def channels(self) -> Sequence[ChannelSpec]:
        return [
            ChannelSpec(
                name="model_input",
                order=4,
                side="policy",
                layer=ChannelLayer.MODEL_INPUT,
                default_tolerance=1e-9,
                description="Detected flag, block pixel centroid, estimated block position.",
            ),
            ChannelSpec(
                name="stochastic_input",
                order=5,
                side="policy",
                layer=ChannelLayer.STOCHASTIC_INPUT,
                default_tolerance=0.0,
            ),
            ChannelSpec(
                name="predicted_chunk",
                order=6,
                side="policy",
                layer=ChannelLayer.PREDICTED_ACTION,
                default_tolerance=1e-9,
            ),
        ]

    def reset(self) -> None:
        self._native = None

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array:
        return rng.standard_normal((CHUNK_SIZE, 2))

    def seed_native(self, seed: int) -> None:
        self._native = np.random.default_rng(seed)

    def perceive(self, image: NDArray[np.uint8]) -> NDArray[np.float64]:
        """Return ``[detected, u, v, x, y]`` from the image using nominal calibration."""
        rgb = _box_blur(image.astype(np.float64))
        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        mask = (red > 40) & (red - green > 35) & (red - blue > 35)
        if mask.sum() < 4:
            return np.array([0.0, np.nan, np.nan, np.nan, np.nan])
        rows, cols = np.nonzero(mask)
        u, v = float(cols.mean()), float(rows.mean())
        x = (u - IMAGE_SIZE / 2 + 0.5) * self._scale
        y = -(v - IMAGE_SIZE / 2 + 0.5) * self._scale
        return np.array([1.0, u, v, x, y])

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        if stochastic_input is not None:
            noise = np.asarray(stochastic_input)
        elif self._native is not None:
            noise = self._native.standard_normal((CHUNK_SIZE, 2))
        else:
            noise = np.zeros((CHUNK_SIZE, 2))
        percept = self.perceive(np.asarray(observation.arrays["image"]))
        pusher = np.asarray(observation.arrays["pusher_pos"], dtype=np.float64).copy()
        target = np.asarray(observation.arrays["target"], dtype=np.float64)

        chunk = np.zeros((CHUNK_SIZE, 2))
        if percept[0] > 0:
            block = percept[3:5]
            direction = target - block
            direction /= max(float(np.linalg.norm(direction)), 1e-9)
            approach = block - STANDOFF * direction
            for k in range(CHUNK_SIZE):
                to_approach = approach - pusher
                behind = float(np.dot(pusher - block, direction)) < -0.03
                lateral = to_approach - np.dot(to_approach, direction) * direction
                if behind and np.linalg.norm(lateral) < 0.02:
                    goal = block + 0.1 * direction  # aligned: push through the block
                else:
                    goal = approach
                delta = goal - pusher
                velocity = delta / CONTROL_DT
                speed = float(np.linalg.norm(velocity))
                if speed > MAX_SPEED:
                    velocity *= MAX_SPEED / speed
                chunk[k] = velocity / MAX_SPEED
                pusher = pusher + velocity * CONTROL_DT
        chunk = np.clip(chunk + self.noise_scale * noise, -1.0, 1.0)
        return InferenceOutput(
            action_chunk=chunk,
            stochastic_input=noise,
            channels={
                "model_input": np.nan_to_num(percept, nan=-1.0),
                "stochastic_input": noise.ravel(),
                "predicted_chunk": chunk.ravel(),
            },
        )
