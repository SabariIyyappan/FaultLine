from pathlib import Path

import pytest
from typer.testing import CliRunner

from faultline import __version__
from faultline.cli import app


def test_version_command_prints_package_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_unusable_store_path_is_explained(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    result = CliRunner().invoke(app, ["list", "--store", str(blocked / "store")])
    assert result.exit_code == 2
    assert "cannot create" in result.output


@pytest.mark.parametrize(
    "command",
    [
        ["show", "abcdef"],
        ["replay", "abcdef"],
        ["rerun", "abcdef"],
        ["diff", "abcdef"],
        ["validate", "abcdef"],
        ["minimize", "abcdef"],
        ["promote", "abcdef", "--name", "x"],
        ["retire", "abcdef", "--reason", "x"],
        ["accept", "abcdef", "--note", "x"],
        ["repair", "plan", "abcdef", "--train", "light=0:1", "--out", "plan.json"],
    ],
    ids=lambda command: " ".join(command[:2]),
)
def test_unknown_capsule_is_explained(command: list[str], tmp_path: Path) -> None:
    result = CliRunner().invoke(app, [*command, "--store", str(tmp_path)])
    assert result.exit_code == 2, result.output
    assert "no capsule 'abcdef' in" in result.output


@pytest.mark.parametrize(
    "command",
    [
        ["repair", "prepare", "--out", "data"],
        ["repair", "train", "--data", "data", "--out", "new"],
        ["verify", "--checkpoint", "new"],
    ],
    ids=lambda command: " ".join(command[:2]),
)
def test_unreadable_plan_is_explained(command: list[str], tmp_path: Path) -> None:
    store = ["--store", str(tmp_path / "store")] if command[0] == "verify" else []
    broken, incomplete = tmp_path / "broken.json", tmp_path / "incomplete.json"
    broken.write_text("nope")
    incomplete.write_text("{}")
    for path, reason in (
        (tmp_path / "missing.json", "cannot read"),
        (tmp_path, "cannot read"),
        (broken, "is not a file from `faultline repair plan`"),
        (incomplete, "is not a file from `faultline repair plan`"),
    ):
        result = CliRunner().invoke(app, [*command, str(path), *store])
        assert result.exit_code == 2, result.output
        assert reason in result.output


def test_unknown_state_lists_the_states(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["list", "--state", "fixed", "--store", str(tmp_path)])
    assert result.exit_code == 2
    assert "candidate" in result.output
    assert "verified" in result.output
