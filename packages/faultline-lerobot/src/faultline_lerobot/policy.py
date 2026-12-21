"""PolicyAdapter for LeRobot policies that accept explicit noise, e.g. SmolVLA and pi0.

The inference path mirrors ``lerobot-eval``: observation -> (optional) environment preprocessor ->
policy preprocessor -> ``predict_action_chunk(batch, noise=...)`` -> policy postprocessor ->
(optional) environment postprocessor. The only difference is that FaultLine supplies the
flow-matching noise, so a capsule can replay the exact action chunk.
"""

from __future__ import annotations

import inspect
import os
import platform
from collections.abc import Callable, Mapping, Sequence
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
from faultline_lerobot import __version__
from faultline_lerobot.batch import (
    DEFAULT_OBSERVATION_KEYS,
    revision_from_snapshot,
    standard_normal_noise,
    to_policy_arrays,
)

Pipeline = Callable[[Any], Any]


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def enable_deterministic_torch() -> None:
    """Ask PyTorch and cuBLAS for deterministic kernels (VerificationMode.DETERMINISTIC)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class LeRobotPolicy:
    """A pretrained LeRobot policy as a FaultLine :class:`~faultline.adapters.PolicyAdapter`."""

    def __init__(
        self,
        checkpoint: str,
        *,
        revision: str | None = None,
        device: str | None = None,
        observation_keys: Mapping[str, str] = DEFAULT_OBSERVATION_KEYS,
        rename_map: Mapping[str, str] | None = None,
        n_action_steps: int | None = None,
        env_preprocessor: Pipeline | None = None,
        env_postprocessor: Pipeline | None = None,
        deterministic: bool = False,
    ) -> None:
        if deterministic:
            enable_deterministic_torch()
        import torch
        from huggingface_hub import snapshot_download
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        local = Path(checkpoint)
        if not local.exists():
            local = Path(snapshot_download(checkpoint, revision=revision))
        self.checkpoint = checkpoint
        self.revision = revision_from_snapshot(local) or revision
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.deterministic = deterministic
        self.observation_keys = dict(observation_keys)
        self.rename_map = dict(rename_map or {})

        config = PreTrainedConfig.from_pretrained(local)
        config.device = self.device
        if n_action_steps is not None:
            config.n_action_steps = n_action_steps
        policy_cls = get_policy_class(config.type)
        self.policy: Any = policy_cls.from_pretrained(local, config=config)
        self.policy.to(self.device).eval()
        self.config: Any = self.policy.config
        if "noise" not in inspect.signature(self.policy.predict_action_chunk).parameters:
            raise TypeError(f"{config.type} does not accept explicit noise in predict_action_chunk")

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(local),
            preprocessor_overrides={
                "device_processor": {"device": self.device},
                "rename_observations_processor": {"rename_map": self.rename_map},
            },
        )
        from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep

        if any(
            isinstance(step, RelativeActionsProcessorStep) and step.enabled
            for step in self.preprocessor.steps
        ):
            raise NotImplementedError(
                "relative-action policies re-anchor queued actions; not supported yet"
            )
        self.env_preprocessor = env_preprocessor
        self.env_postprocessor = env_postprocessor
        action_feature = self.config.output_features["action"]
        self.action_dim = int(action_feature.shape[0])
        self.noise_dim = int(getattr(self.config, "max_action_dim", self.action_dim))
        self._torch = torch

    # ------------------------------------------------------------------ identity
    def identity(self) -> PolicyIdentity:
        torch = self._torch
        runtime = {"device": self.device, "python": platform.python_version()}
        if self.device.startswith("cuda") and torch.cuda.is_available():
            runtime["gpu"] = torch.cuda.get_device_name(0)
            runtime["cuda"] = str(torch.version.cuda)
        return PolicyIdentity(
            name=str(self.config.type),
            checkpoint=self.checkpoint,
            revision=self.revision,
            config={
                "chunk_size": int(self.config.chunk_size),
                "n_action_steps": int(self.config.n_action_steps),
                "num_steps": int(getattr(self.config, "num_steps", 0)),
                "rename_map": dict(self.rename_map),
                "deterministic": self.deterministic,
            },
            processor_revision=self.revision,
            action_chunk=ActionChunkConfig(
                chunk_size=int(self.config.chunk_size),
                n_action_steps=int(self.config.n_action_steps),
            ),
            versions={
                "lerobot": _version("lerobot"),
                "torch": _version("torch"),
                "transformers": _version("transformers"),
                "faultline-lerobot": __version__,
            },
            runtime=runtime,
        )

    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            stochastic_input_control=True,
            deterministic_inference=self.deterministic or not self.device.startswith("cuda"),
            exposes_model_input=True,
        )

    def channels(self) -> Sequence[ChannelSpec]:
        return [
            ChannelSpec(
                name="model_input",
                order=3,
                side="policy",
                layer=ChannelLayer.MODEL_INPUT,
                default_tolerance=1e-6,
                description="Normalized proprioceptive state the model receives.",
            ),
            ChannelSpec(
                name="stochastic_input",
                order=4,
                side="policy",
                layer=ChannelLayer.STOCHASTIC_INPUT,
                default_tolerance=0.0,
            ),
            ChannelSpec(
                name="predicted_chunk",
                order=5,
                side="policy",
                layer=ChannelLayer.PREDICTED_ACTION,
                default_tolerance=1e-5,
            ),
        ]

    # ------------------------------------------------------------------ inference
    def reset(self) -> None:
        self._native: Any = None
        self.policy.reset()
        for pipeline in (self.preprocessor, self.postprocessor):
            pipeline.reset()

    def sample_stochastic_input(self, rng: np.random.Generator) -> Array:
        return standard_normal_noise(rng, int(self.config.chunk_size), self.noise_dim)

    def plant_bug(self, name: str) -> bool:
        """Planted bugs for `faultline experiment drift-bugs`."""
        if name != "bfloat16":
            return False
        self._autocast = self._torch.bfloat16
        return True

    def seed_native(self, seed: int) -> None:
        """Draw noise as LeRobot does without FaultLine: a torch generator on the model's device.

        The same seed gives different noise on different devices.
        """
        self._native = self._torch.Generator(device=self.device).manual_seed(seed)

    def infer(self, observation: Observation, stochastic_input: Array | None) -> InferenceOutput:
        torch = self._torch
        native = getattr(self, "_native", None)
        if stochastic_input is not None:
            noise = np.asarray(stochastic_input, dtype=np.float32)
        elif native is not None:
            size = (int(self.config.chunk_size), self.noise_dim)
            drawn = torch.randn(size, generator=native, device=self.device, dtype=torch.float32)
            noise = drawn.cpu().numpy()
        else:
            raise ValueError("LeRobotPolicy needs an explicit stochastic input")
        arrays = to_policy_arrays(observation.arrays, self.observation_keys)
        batch: dict[str, Any] = {key: torch.from_numpy(value) for key, value in arrays.items()}
        batch["task"] = [observation.instruction or ""]
        if self.env_preprocessor is not None:
            batch = self.env_preprocessor(batch)
        batch = self.preprocessor(batch)
        state_key = self.observation_keys.get("state")
        model_input = batch.get(state_key) if state_key else None
        precision = getattr(self, "_autocast", None)  # planted bug: lower precision
        autocast = torch.autocast(
            device_type=self.device.split(":")[0],
            dtype=precision or torch.float32,
            enabled=precision is not None,
        )
        with torch.inference_mode(), autocast:
            chunk = self.policy.predict_action_chunk(
                batch, noise=torch.from_numpy(noise)[None].to(self.device)
            )
        chunk = chunk.float()
        actions = self.postprocessor(chunk)
        if self.env_postprocessor is not None:
            actions = self.env_postprocessor({"action": actions})["action"]
        array = actions.detach().float().cpu().numpy()[0].astype(np.float64)
        channels: dict[str, Array] = {
            "stochastic_input": noise.ravel(),
            "predicted_chunk": array.ravel(),
        }
        if model_input is not None:
            channels["model_input"] = model_input.detach().float().cpu().numpy().ravel()
        return InferenceOutput(action_chunk=array, stochastic_input=noise, channels=channels)
