"""Repair backend: edit PushT demonstrations as a plan allows, then fine-tune with LeRobot.

The perturbations only change the image, so a demonstration's actions stay correct when its images are
edited with the same function that the simulator adapter uses. Needs ``lerobot[training]``.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from faultline.ids import content_id, sha256_file
from faultline.schema import AxisKind, RepairLineage, RepairPlan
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


def sample_values(plan: RepairPlan, rng: np.random.Generator) -> dict[str, float | int]:
    """One perturbation from the plan's training ranges."""
    values: dict[str, float | int] = {}
    for item in plan.training_ranges:
        if plan.space.axis(item.axis).kind is AxisKind.DISCRETE:
            values[item.axis] = int(rng.integers(int(item.low), int(item.high) + 1))
        else:
            values[item.axis] = float(rng.uniform(item.low, item.high))
    return values


def edited_copies(episodes: int, clean_fraction: float) -> int:
    """How many edited episodes to add to ``episodes`` clean ones."""
    if clean_fraction <= 0:
        raise ValueError("this backend keeps every clean demonstration; use a clean share above 0")
    return round(episodes * (1 - clean_fraction) / clean_fraction)


class PushtRepair:
    name = "faultline-pusht/lerobot-train"

    def prepare(self, plan: RepairPlan, out_dir: Path) -> RepairLineage:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        source: Any = LeRobotDataset(DATASET, revision=DATASET_REVISION)
        total = int(source.meta.total_episodes)
        count = min(total, _setting("EPISODES", total))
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
        plan_id = content_id(plan)
        rng = np.random.default_rng(int(plan_id[:12], 16))
        extra = edited_copies(count, plan.clean_fraction)
        jobs: list[tuple[int, dict[str, float | int]]] = [(e, {}) for e in range(count)]
        jobs += [(e % count, sample_values(plan, rng)) for e in range(extra)]
        starts = [int(source.meta.episodes[e]["dataset_from_index"]) for e in range(count)]
        ends = [int(source.meta.episodes[e]["dataset_to_index"]) for e in range(count)]

        by_episode: dict[int, list[dict[str, float | int]]] = {}
        for episode, values in jobs:
            by_episode.setdefault(episode, []).append(values)
        for episode, variants in sorted(by_episode.items()):
            frames = [source[i] for i in range(starts[episode], ends[episode])]
            pictures = np.stack(
                [np.rint(f[CAMERA].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for f in frames]
            )
            for values in variants:
                edited = perturb_image(pictures, values)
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
        return RepairLineage(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            plan_id=plan_id,
            backend=self.name,
            source_data=DATASET,
            source_revision=DATASET_REVISION,
            method="re-rendered images of human demonstrations",
            capsules=tuple(t.capsule_id for t in plan.targets),
            examples=len(jobs),
            clean_fraction=count / len(jobs),
            settings={"clean_episodes": count, "edited_episodes": extra},
        )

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
