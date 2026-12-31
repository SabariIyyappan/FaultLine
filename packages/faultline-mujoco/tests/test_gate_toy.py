from __future__ import annotations

import json
from pathlib import Path

import mujoco
import pytest
from typer.testing import CliRunner

from faultline.cli import app
from faultline.store.index import CapsuleStore
from faultline_mujoco import __version__

TOY = ("--stack", "mujoco-toy")
BUILT_IN = f"faultline-mujoco@{__version__}"


@pytest.mark.skipif(
    int(mujoco.__version__.split(".")[0]) < 4,
    reason="with MuJoCo 3.17 the toy fails 10-20% of clean episodes with any checkpoint (0 of 90 "
    "with 4.2), so the few episodes of this test cannot decide; test_gate.py needs no simulator",
)
def test_a_returned_failure_blocks_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FAULTLINE_POLICY_CHECKPOINT", raising=False)
    store, plan, good = str(tmp_path / "store"), str(tmp_path / "plan"), tmp_path / "good.json"
    good.write_text('{"min_red": 6, "min_contrast": 5}')

    def run(*args: str, code: int = 0) -> str:
        result = CliRunner().invoke(app, [*args, "--store", store])
        assert result.exit_code == code, result.output
        return result.output

    run("capture", *TOY, "--episodes", "1", "-p", "light=0.08")
    with CapsuleStore(Path(store)) as opened:
        capsule_id = opened.list()[0].capsule_id
    run("baseline", *TOY, "--episodes", "12")
    run("validate", capsule_id)
    run("promote", capsule_id, "--name", "dim-light")
    run(
        "repair", "plan", "dim-light", "--train", "light=0.08:0.8", "--episodes", "8", "--out", plan
    )
    run("verify", plan, "--checkpoint", str(good))
    run("accept", "dim-light")

    gate = ("gate", *TOY, "--clean-episodes", "6", "--checkpoint")
    out = tmp_path / "gate.json"
    assert "Gate: passed" in run(*gate, str(good), "--out", str(out))
    assert json.loads(out.read_text())["cases"][0]["name"] == "dim-light"
    assert "the failure is back" in run(*gate, BUILT_IN, code=1)
    # A checkpoint that cannot be loaded is an error, not a verdict.
    run(*gate, str(tmp_path / "missing.json"), code=2)


def test_a_stack_that_ignores_the_checkpoint_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from faultline.cli import compare
    from faultline_mujoco.stack import make_stack

    monkeypatch.setattr(compare, "stack_with_checkpoint", lambda name, checkpoint: make_stack())
    result = CliRunner().invoke(
        app, ["gate", *TOY, "--checkpoint", "new", "--store", str(tmp_path / "store")]
    )
    assert result.exit_code == 2
    assert "FAULTLINE_POLICY_CHECKPOINT" in result.output
