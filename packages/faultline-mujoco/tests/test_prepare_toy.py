from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from faultline.cli import app
from faultline.repair.prepare import choose_copies
from faultline.schema import PerturbationPoint, RepairPlan
from faultline.store.index import CapsuleStore
from faultline_mujoco.env import ToyPushEnv


def test_a_captured_failure_becomes_training_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FAULTLINE_POLICY_CHECKPOINT", raising=False)
    store = ("--store", str(tmp_path / "store"))
    toy, plan_file, out = ("--stack", "mujoco-toy"), tmp_path / "plan.json", tmp_path / "data"

    def run(*args: str) -> str:
        result = CliRunner().invoke(app, list(args))
        assert result.exit_code == 0, result.output
        return result.output

    run("capture", *toy, "--episodes", "1", "-p", "light=0.08", "-p", "camera_dx=0.002", *store)
    with CapsuleStore(tmp_path / "store") as opened:
        capsule_id = opened.list()[0].capsule_id
    run("baseline", *toy, "--episodes", "12", *store)
    run("validate", capsule_id, *store)
    report = tmp_path / "minimized.json"
    run("minimize", capsule_id, "--halvings", "1", "--out", str(report), *store)
    run("promote", json.loads(report.read_text())["child_id"], "--name", "dim-light", *store)
    ranges = ("--train", "light=0.08:0.8")
    run("repair", "plan", "dim-light", *ranges, "--out", str(plan_file), *store)
    run("repair", "prepare", str(plan_file), "--out", str(out))

    plan = RepairPlan.model_validate_json(plan_file.read_text(encoding="utf-8"))
    files = sorted(out.glob("*.npz"))
    copies = choose_copies(plan, len(files) // 2)
    assert len(files) == len(copies) == 12
    originals: dict[int, dict[str, np.ndarray]] = {}
    for file, copy in zip(files, copies, strict=True):
        data = dict(np.load(file))
        assert int(data["demo"]) == copy.demo
        if not copy.changes:
            originals[copy.demo] = data
            continue
        # The same motion and actions, seen in another light.
        original = originals[copy.demo]
        assert np.array_equal(data["actions"], original["actions"])
        assert np.array_equal(data["pusher_pos"], original["pusher_pos"])
        assert not np.array_equal(data["images"], original["images"])
    # Demonstration 0 was recorded in scene 0; its copy starts with what the policy would see there.
    changed = next(i for i, c in enumerate(copies) if c.demo == 0 and c.changes)
    env = ToyPushEnv()
    env.build(env.recipe(PerturbationPoint(values=dict(copies[changed].changes))))
    seen = env.reset(0).arrays["image"]
    env.close()
    assert np.array_equal(np.load(files[changed])["images"][0], seen)
