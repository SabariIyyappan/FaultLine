from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from faultline.cli import app
from faultline.store.index import CapsuleStore


def test_capture_list_and_show(tmp_path: Path) -> None:
    store = tmp_path / "store"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "capture",
            "--stack",
            "mujoco-toy",
            "--store",
            str(store),
            "--episodes",
            "3",
            "-p",
            "light=0.08",
            "--eval-id",
            "eval-test",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "eval-test: 0/3 episodes succeeded" in result.output

    with CapsuleStore(store) as opened:
        capsules = opened.list()
    assert len(capsules) == 3
    assert {c.failure_mode for c in capsules} == {"timeout"}

    listing = runner.invoke(app, ["list", "--store", str(store)])
    assert listing.exit_code == 0
    assert listing.output.count("candidate") == 3

    shown = runner.invoke(app, ["show", capsules[0].capsule_id[:10], "--store", str(store)])
    assert shown.exit_code == 0, shown.output
    assert '"light": 0.08' in shown.output


def test_stacks_command_lists_toy_stack() -> None:
    result = CliRunner().invoke(app, ["stacks"])
    assert "mujoco-toy" in result.output
