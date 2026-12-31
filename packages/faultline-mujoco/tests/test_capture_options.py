from pathlib import Path

import pytest
from typer.testing import CliRunner

from faultline.cli import app


@pytest.mark.parametrize(
    ("setting", "reason"),
    [
        ("nope=1", "unknown perturbation axis 'nope'"),
        ("light=99", "out of bounds for axis 'light'"),
        ("light=dim", "out of bounds for axis 'light'"),
        ("light", "expected NAME=VALUE"),
    ],
)
def test_wrong_setting_is_explained(setting: str, reason: str, tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["capture", "--stack", "mujoco-toy", "-p", setting, "--store", str(tmp_path)]
    )
    assert result.exit_code == 2, result.output
    assert reason in result.output
