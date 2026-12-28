from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from faultline.cli import app
from faultline.store.index import CapsuleStore


def test_baseline_and_validate_commands(tmp_path: Path) -> None:
    store, out = str(tmp_path / "store"), tmp_path / "reports.json"
    runner = CliRunner()

    def run(*args: str, code: int = 0) -> str:
        result = runner.invoke(app, [*args, "--store", store])
        assert result.exit_code == code, result.output
        return result.output

    run("capture", "--stack", "mujoco-toy", "--episodes", "1", "-p", "light=0.08")
    with CapsuleStore(Path(store)) as opened:
        capsule_id = opened.list()[0].capsule_id

    assert "faultline baseline --stack mujoco-toy" in run("validate", capsule_id, code=2)
    assert "clean episodes failed" in run("baseline", "--stack", "mujoco-toy", "--episodes", "12")
    assert "validated: failed again in" in run("validate", capsule_id, "--out", str(out))
    assert json.loads(out.read_text())[0]["verdict"] == "validated"

    shown = run("show", capsule_id)
    assert "state     confirmed" in shown
    assert "clean rate" in shown
    assert "already confirmed" in run("validate", capsule_id, code=2)
