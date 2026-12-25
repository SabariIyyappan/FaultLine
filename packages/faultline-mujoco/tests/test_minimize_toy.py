from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from faultline.cli import app
from faultline.store.index import CapsuleStore


def test_irrelevant_camera_shift_is_removed(tmp_path: Path) -> None:
    store, out = str(tmp_path / "store"), tmp_path / "report.json"

    def run(*args: str, code: int = 0) -> str:
        result = CliRunner().invoke(app, [*args, "--store", store])
        assert result.exit_code == code, result.output
        return result.output

    toy = ("--stack", "mujoco-toy")
    run("capture", *toy, "--episodes", "1", "-p", "light=0.08", "-p", "camera_dx=0.002")
    with CapsuleStore(Path(store)) as opened:
        capsule_id = opened.list()[0].capsule_id
    assert "not confirmed" in run("minimize", capsule_id, code=2)
    run("baseline", *toy, "--episodes", "12")
    run("validate", capsule_id)
    run("minimize", capsule_id, "--halvings", "1", "--out", str(out))
    report = json.loads(out.read_text())
    assert report["status"] == "minimized"
    assert report["minimized"]["values"]["camera_dx"] == 0.0
    assert report["minimized"]["values"]["light"] < 0.8
    assert "promoted" in run("promote", report["child_id"], "--name", "dim-light")
    assert "state     promoted" in run("show", "dim-light")
    run("retire", "dim-light", "--reason", "scene changed")
    assert "scene changed" in run("show", "dim-light")
