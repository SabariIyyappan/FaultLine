"""Training data from the PushT demonstrations, and fine-tuning with LeRobot.

The perturbations only change the image, so a demonstration's actions stay correct when its images are
edited with the same function that the simulator adapter uses. Needs ``lerobot[training]``.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from faultline.adapters import DemoCopy
from faultline.ids import content_id, sha256_file
from faultline.schema import RepairLineage, RepairPlan
from faultline_pusht.perturbations import perturb_image

DATASET = "lerobot/pusht"
DATASET_REVISION = "7628202a2180972f291ba1bc6723834921e72c19"
STEPS = 3000
BATCH_SIZE = 64
SEED = 0
CAMERA = "observation.image"
COPIED = ("observation.state", "action")


def _setting(name: str, default: int) -> int:
    return int(os.environ.get(f"FAULTLINE_REPAIR_{name}") or default)


class PushtDemonstrations:
    source = DATASET
    revision: str | None = DATASET_REVISION

    def count(self) -> int:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        total = int(LeRobotDatasetMetadata(DATASET, revision=DATASET_REVISION).total_episodes)
        return min(total, _setting("EPISODES", total))

    def write(self, copies: Sequence[DemoCopy], out_dir: Path) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        source: Any = LeRobotDataset(DATASET, revision=DATASET_REVISION)
        features = {
            CAMERA: {**source.meta.features[CAMERA], "dtype": "image"},
            **{name: source.meta.features[name] for name in COPIED},
        }
        features[CAMERA].pop("info", None)
        features[CAMERA].pop("video_info", None)
        target: Any = LeRobotDataset.create(
            "faultline/repair",
            fps=int(source.meta.fps),
            features=features,
            root=out_dir / "dataset",
            use_videos=False,
            image_writer_threads=8,
        )
        for demo, group in groupby(copies, key=lambda copy: copy.demo):
            episode = source.meta.episodes[demo]
            first, end = int(episode["dataset_from_index"]), int(episode["dataset_to_index"])
            frames = [source[i] for i in range(first, end)]
            pictures = np.stack(
                [np.rint(f[CAMERA].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for f in frames]
            )
            for copy in group:
                edited = perturb_image(pictures, copy.changes)
                for frame, picture in zip(frames, edited, strict=True):
                    target.add_frame(
                        {
                            CAMERA: picture,
                            **{name: frame[name].numpy() for name in COPIED},
                            "task": frame["task"],
                        }
                    )
                target.save_episode()
        target.finalize()


class PushtTrainer:
    """Used for FaultLine's own experiments. Teams train as they like."""

    def train(self, plan: RepairPlan, data_dir: Path, out_dir: Path) -> Path:
        from huggingface_hub import snapshot_download

        lineage_file = data_dir / "lineage.json"
        lineage = RepairLineage.model_validate_json(lineage_file.read_text(encoding="utf-8"))
        if lineage.plan_id != content_id(plan):
            raise ValueError("the training data was made for another plan")
        base = plan.base_policy.checkpoint
        if not Path(base).exists():
            base = snapshot_download(base, revision=plan.base_policy.revision)
        settings: dict[str, Any] = {
            "steps": _setting("STEPS", STEPS),
            "batch_size": _setting("BATCH_SIZE", BATCH_SIZE),
            "seed": _setting("SEED", SEED),
            "device": plan.base_policy.runtime.get("device", "cpu"),
        }
        command = [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--policy.path={base}",
            f"--policy.device={settings['device']}",
            "--policy.push_to_hub=false",
            "--dataset.repo_id=faultline/repair",
            f"--dataset.root={(data_dir / 'dataset').resolve()}",
            f"--output_dir={out_dir.resolve()}",
            f"--steps={settings['steps']}",
            f"--batch_size={settings['batch_size']}",
            f"--seed={settings['seed']}",
            f"--save_freq={settings['steps']}",
            f"--num_workers={_setting('WORKERS', 4)}",
            "--log_freq=100",
            "--env_eval_freq=0",
            "--trackio.enable=false",
        ]
        subprocess.run(command, check=True)
        checkpoint = out_dir / "checkpoints" / "last" / "pretrained_model"
        finished = lineage.model_copy(
            update={
                "settings": {**lineage.settings, **settings},
                "checkpoint_hash": weights_hash(checkpoint),
            }
        )
        (checkpoint / "lineage.json").write_text(
            finished.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return checkpoint.resolve()


def weights_hash(checkpoint: Path) -> str:
    """SHA-256 over the weights and the processors, which also change what the policy does."""
    digest = hashlib.sha256()
    for path in sorted(checkpoint.glob("*.safetensors")):
        digest.update(f"{path.name}:{sha256_file(path)}\n".encode())
    return digest.hexdigest()
