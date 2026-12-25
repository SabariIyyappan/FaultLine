"""Policy adapter: the public LeRobot checkpoint `lerobot/diffusion_pusht` for FaultLine."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import cached_property
from importlib.metadata import version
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
from faultline_pusht import N_OBS_STEPS, __version__

CHECKPOINT = "lerobot/diffusion_pusht"
REVISION = "046fc281b07dcb97b191aaf3d48b457347f3dabe"
CHUNK_SIZE = 8  # LeRobot returns only the part of its 16-step horizon that is executed
N_ACTION_STEPS = 8
LIBRARIES = ("lerobot", "torch", "torchvision", "diffusers", "numpy")


class PushtPolicy:
    def __init__(self) -> None:
        # Read now, so two stacks in one process can hold two checkpoints.
        self._checkpoint = os.environ.get("FAULTLINE_POLICY_CHECKPOINT") or CHECKPOINT
        chosen = os.environ.get("FAULTLINE_POLICY_REVISION")
        self._revision = chosen or (REVISION if self._checkpoint == CHECKPOINT else None)
        self._content_hash = None
        if Path(self._checkpoint).exists():
            from faultline_pusht.repair import weights_hash

            self._content_hash = weights_hash(Path(self._checkpoint))
        elif self._revision is None:
            raise ValueError("set FAULTLINE_POLICY_REVISION to a commit of the Hub checkpoint")

    @cached_property
    def _device(self) -> str:
        chosen = os.environ.get("FAULTLINE_POLICY_DEVICE")
        if chosen:
            return chosen
        import torch

        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"

    def identity(self) -> PolicyIdentity:
        return PolicyIdentity(
            name="diffusion",
            checkpoint=self._checkpoint,
            content_hash=self._content_hash,
            # A commit hash, so weights and processors cannot change under it.
            revision=self._revision,
            processor_revision=self._revision,
            config={"noise_scheduler": "DDPM", "n_obs_steps": N_OBS_STEPS, "sampler_rng": "cpu"},
            action_chunk=ActionChunkConfig(chunk_size=CHUNK_SIZE, n_action_steps=N_ACTION_STEPS),
            versions={"faultline-pusht": __version__, **{n: version(n) for n in LIBRARIES}},
            runtime={"device": self._device},
        )

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            stochastic_input_control=True,  # one seed drives every draw of the DDPM sampler
            deterministic_inference=True,
            exposes_model_input=True,
        )

    def channels(self) -> Sequence[ChannelSpec]:
        return [
            ChannelSpec(
                name="model_input",
                order=10,
                side="policy",
                layer=ChannelLayer.MODEL_INPUT,
                default_tolerance=1e-9,
                description="Normalized images, then normalized agent positions, flattened.",
            ),
            ChannelSpec(
                name="predicted_chunk",
                order=11,
                side="policy",
                layer=ChannelLayer.PREDICTED_ACTION,
                units="px",
                default_tolerance=1e-9,
            ),
        ]

    def reset(self) -> None:
        """`infer` bypasses LeRobot's observation and action queues; only native noise is reset."""
        self._native: Any = None

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array | None:
        """A seed, because DDPM draws new noise at every one of its 100 denoising steps."""
        return rng.integers(0, 2**31, size=1)

    def plant_bug(self, name: str) -> bool:
        """Planted bugs for `faultline experiment drift-bugs`."""
        if name != "bfloat16":
            return False
        import torch

        self._autocast = torch.bfloat16
        return True

    def seed_native(self, seed: int) -> None:
        """Draw noise as a team would without FaultLine: a torch generator on the model's device.

        `infer` then reports every draw (the starting noise and one per denoising step), so a
        capsule can replay them on any device. The same seed gives other noise on another device.
        """
        import torch

        self._model  # noqa: B018 - load first, so the device is settled
        self._native = torch.Generator(device=self._device).manual_seed(seed)

    @cached_property
    def _model(self) -> tuple[Any, Any, Any]:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if self._device.startswith("cuda"):
            # Deterministic GPU kernels, so a rerun on the same GPU repeats exactly.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            import torch

            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
        policy = DiffusionPolicy.from_pretrained(self._checkpoint, revision=self._revision)
        policy.to(self._device).eval()
        config = policy.config
        if (config.n_obs_steps, config.n_action_steps) != (N_OBS_STEPS, N_ACTION_STEPS):
            raise ValueError("the checkpoint's step settings do not match this adapter")
        preprocess, postprocess = make_pre_post_processors(
            config,
            pretrained_path=self._checkpoint,
            pretrained_revision=self._revision,
            preprocessor_overrides={"device_processor": {"device": self._device}},
        )
        return policy, preprocess, postprocess

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        import torch

        native = getattr(self, "_native", None)
        if stochastic_input is None and native is None:
            raise ValueError("this policy needs a sampler seed")
        policy, preprocess, postprocess = self._model

        # The observation already holds the last N_OBS_STEPS frames; process them as a batch.
        pixels = np.ascontiguousarray(observation.arrays["pixels"])
        agent_pos = np.array(observation.arrays["agent_pos"], dtype=np.float32)
        batch = preprocess(
            {
                "observation.image": torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255,
                "observation.state": torch.from_numpy(agent_pos),
            }
        )
        image, state = batch["observation.image"], batch["observation.state"]

        model = policy.diffusion
        precision = getattr(self, "_autocast", None)  # planted bug: lower precision
        autocast = torch.autocast(
            device_type=str(self._device).split(":")[0],
            dtype=precision or torch.float32,
            enabled=precision is not None,
        )
        with torch.no_grad(), autocast:
            condition = model._prepare_global_conditioning(
                {
                    "observation.state": state[None],  # (batch, steps, 2)
                    "observation.images": image[None, :, None],  # (batch, steps, cameras, C, H, W)
                }
            )
            supplied = None if stochastic_input is None else np.asarray(stochastic_input)
            if supplied is not None and supplied.size == 1:
                # LeRobot's `predict_action_chunk` accepts the first noise but not a generator for
                # the noise DDPM adds later, so call the sampler below it. A private CPU generator
                # drives all draws.
                generator = torch.Generator(device="cpu").manual_seed(int(supplied.ravel()[0]))
                noise = torch.randn(1, policy.config.horizon, 2, generator=generator)
                actions = model.conditional_sample(
                    1, global_cond=condition, generator=generator, noise=noise
                )
            else:
                actions, draws = _sample_with_draws(model, condition, supplied, native)
                stochastic_input = draws
        first = N_OBS_STEPS - 1  # the horizon starts at the oldest observation
        executed = actions[0, first : first + CHUNK_SIZE].float()
        chunk = postprocess(executed).cpu().numpy().astype(np.float64)
        return InferenceOutput(
            action_chunk=chunk,
            stochastic_input=stochastic_input,
            channels={
                "model_input": torch.cat([image.flatten(), state.flatten()]).cpu().numpy(),
                "predicted_chunk": chunk,
            },
        )


def _sample_with_draws(
    model: Any, condition: Any, supplied: np.ndarray | None, generator: Any
) -> tuple[Any, np.ndarray]:
    """DDPM sampling where every random draw is either given or recorded.

    Draw 0 is the starting noise and draw k the noise added at the k-th denoising step. Missing
    draws come from ``generator``, on the model's device. Diffusers draws the step noise itself, so
    each step runs with a fixed CPU generator and that known draw is swapped for ours: the result
    depends only on the inputs and the draws, as replay needs.
    """
    import torch

    scheduler = model.noise_scheduler
    if scheduler.config.variance_type != "fixed_small":
        raise ValueError("recorded draws are only supported for DDPM with fixed_small variance")
    device = next(model.parameters()).device
    shape = (1, model.config.horizon, 2)
    scheduler.set_timesteps(model.num_inference_steps)
    timesteps = list(scheduler.timesteps)
    if supplied is not None and supplied.shape != (len(timesteps), *shape[1:]):
        raise ValueError(f"expected draws of shape {(len(timesteps), *shape[1:])}")

    def draw(index: int) -> Any:
        if supplied is not None:
            return torch.from_numpy(np.ascontiguousarray(supplied[index], dtype=np.float32))[
                None
            ].to(device)
        return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)

    draws = [draw(0)]
    sample = draws[0]
    for index, t in enumerate(timesteps):
        output = model.unet(
            sample, torch.full((1,), t, dtype=torch.long, device=device), global_cond=condition
        )
        known = torch.Generator(device="cpu").manual_seed(0)
        stepped = scheduler.step(output, t, sample, generator=known).prev_sample
        if t > 0:
            known_draw = torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(0))
            ours = draw(index + 1)
            draws.append(ours)
            std = scheduler._get_variance(t) ** 0.5
            sample = stepped.float() + std * (ours - known_draw.to(device))
        else:
            sample = stepped
    recorded = torch.cat(draws).cpu().numpy().astype(np.float32)
    return sample, recorded
