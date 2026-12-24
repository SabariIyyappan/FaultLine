"""Film one captured robot-arm failure and its reruns (SmolVLA on LIBERO).

    FAULTLINE_LIBERO_SUITE=libero_10 FAULTLINE_LIBERO_TASK=4 FAULTLINE_POLICY_DEVICE=mps \
      .faultline/venvs/libero/bin/python website/scripts/film_libero.py CAPSULES OUT

The rule was set before any run: take captured failures from the lowest seed up, rerun each
ATTEMPTS times from its seed alone, and stop at the first failure where one of those succeeds. The
first success is the one shown. Failures passed over on the way are listed in takes.json.

The original is filmed by feeding its recorded actions back in. That footage, and the capsule
rerun, are checked against the recorded trace, so extra filming cannot quietly change the physics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from faultline.adapters import Array, StepOutput
from faultline.replay.compare import classify, compare_traces
from faultline.replay.engine import action_replay_control, captured_rerun_control, prepare
from faultline.rollout import RolloutControl, rollout
from faultline.schema import JoinKey
from faultline.store.capsule import read_capsule
from faultline.trace import TraceRecorder
from faultline_libero.stack import make_smolvla_stack

ATTEMPTS = 5
NOISE_SEED = 1_000_003  # the seeds `faultline rerun --seed-only` uses
SIZE = 512


class Camera(TraceRecorder):
    """Records the trace and one camera frame per step."""

    def __init__(self, env: Any, folder: Path) -> None:
        super().__init__()
        self.env, self.folder = env, folder
        folder.mkdir(parents=True, exist_ok=True)

    def on_step(self, key: JoinKey, action: Array, output: StepOutput) -> None:
        super().on_step(key, action, output)
        sim = self.env._env.sim
        frame = sim.render(camera_name="agentview", width=SIZE, height=SIZE)[::-1]
        cv2.imwrite(
            str(self.folder / f"{len(self.trace.steps) - 1:04d}.jpg"),
            cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )


def main() -> None:
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    capsules = [read_capsule(p.parent) for p in source.glob("*/manifest.json")]
    capsules.sort(key=lambda c: c.manifest.episode.seed)
    stack = make_smolvla_stack()
    passed_over: list[dict[str, object]] = []

    for capsule in capsules:
        prepared, name = prepare(capsule), capsule.capsule_id[:12]

        def film(
            label: str, control: RolloutControl, *, prepared=prepared, capsule=capsule, name=name
        ) -> dict[str, object]:
            camera = Camera(stack.env, out / name / label)
            rollout(
                stack.env,
                stack.policy,
                prepared.spec(label),
                camera,
                eval_id="web",
                control=control,
            )
            use_policy = control.use_policy
            match = compare_traces(
                prepared.trace,
                camera.trace,
                capsule.manifest.channels,
                include_policy=use_policy,
            )
            take = {
                "label": label,
                "success": camera.trace.success,
                "steps": len(camera.trace.steps),
                "level": classify(match).value,
                "maxError": max(check.max_error for check in match.env.values()),
            }
            print(name, take, flush=True)
            np.savez(
                out / name / f"{label}.npz",
                eef=[step.channels["eef_pos"] for step in camera.trace.steps],
            )
            return take

        attempts = [
            film(f"seed-{i + 1}", RolloutControl(policy_noise_seed=NOISE_SEED + i))
            for i in range(ATTEMPTS)
        ]
        seed = capsule.manifest.episode.seed
        wins = [take for take in attempts if take["success"]]
        if not wins:
            passed_over.append({"capsule": name, "seed": seed, "attempts": ATTEMPTS})
            continue
        takes = {
            "capsule": name,
            "seed": seed,
            "instruction": stack.env.instruction,
            "passedOver": passed_over,
            "original": film("original", action_replay_control(prepared)),
            "rerun": film("capsule", captured_rerun_control(prepared)),
            "attempts": attempts,
            "shown": wins[0]["label"],
        }
        (out / "takes.json").write_text(json.dumps(takes, indent=2) + "\n")
        print(json.dumps(takes), flush=True)
        return


if __name__ == "__main__":
    main()
