from pathlib import Path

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
