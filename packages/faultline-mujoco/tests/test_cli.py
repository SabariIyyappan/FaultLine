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


def test_replay_and_rerun_commands(tmp_path: Path) -> None:
    store = tmp_path / "store"
    runner = CliRunner()
    captured = runner.invoke(
        app,
        [
            "capture",
            "--stack",
            "mujoco-toy",
            "--store",
            str(store),
            "--episodes",
            "1",
            "-p",
            "light=0.08",
        ],
    )
    assert captured.exit_code == 0, captured.output
    with CapsuleStore(store) as opened:
        capsule_id = opened.list()[0].capsule_id

    replayed = runner.invoke(app, ["replay", capsule_id, "--store", str(store)])
    assert replayed.exit_code == 0, replayed.output
    assert "action replay: exact_execution_replay" in replayed.output

    rerun = runner.invoke(
        app,
        [
            "rerun",
            capsule_id,
            "--store",
            str(store),
            "--fresh-noise",
            "-n",
            "3",
            "--reference-rate",
            "0.05",
        ],
    )
    assert rerun.exit_code == 0, rerun.output
    assert "reproduced failure mode in 3/3" in rerun.output

    with CapsuleStore(store) as opened:
        kinds = [a.kind.value for a in opened.attempts(capsule_id)]
    assert kinds == ["action_replay", "policy_rerun"]


def test_calibrate_and_diff_commands(tmp_path: Path) -> None:
    store = tmp_path / "store"
    runner = CliRunner()
    calibrated = runner.invoke(
        app, ["calibrate", "--stack", "mujoco-toy", "--store", str(store), "--episodes", "1"]
    )
    assert calibrated.exit_code == 0, calibrated.output
    assert "image" in calibrated.output

    captured = runner.invoke(
        app,
        [
            "capture",
            "--stack",
            "mujoco-toy",
            "--store",
            str(store),
            "--episodes",
            "1",
            "-p",
            "light=0.08",
        ],
    )
    assert captured.exit_code == 0, captured.output
    with CapsuleStore(store) as opened:
        capsule_id = opened.list()[0].capsule_id

    report_path = tmp_path / "divergence.json"
    diffed = runner.invoke(
        app, ["diff", capsule_id, "--store", str(store), "--out", str(report_path)]
    )
    assert diffed.exit_code == 0, diffed.output
    assert "faithful" in diffed.output
    assert "Verdict: reproduced" in diffed.output
    assert "Reset check: the environment's own reset gives the saved start" in diffed.output
    assert report_path.exists()


def test_adapter_check_then_capture_uses_measured_capabilities(tmp_path: Path) -> None:
    store = tmp_path / "store"
    runner = CliRunner()
    checked = runner.invoke(
        app, ["adapter", "check", "--stack", "mujoco-toy", "--store", str(store)]
    )
    assert checked.exit_code == 0, checked.output
    assert "identity_stable" in checked.output
    assert "stable across repeated calls and a fresh process" in checked.output
    assert "conformance passed" in checked.output

    captured = runner.invoke(
        app,
        [
            "capture",
            "--stack",
            "mujoco-toy",
            "--store",
            str(store),
            "--episodes",
            "1",
            "-p",
            "light=0.08",
        ],
    )
    assert captured.exit_code == 0, captured.output
    assert "using measured capabilities" in captured.output
    with CapsuleStore(store) as opened:
        capsule = opened.get(opened.list()[0].capsule_id)
    assert capsule.manifest.capabilities.measured
