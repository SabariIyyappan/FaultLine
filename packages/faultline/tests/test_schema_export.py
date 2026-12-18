from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from faultline.cli import app
from faultline.schema.export import PUBLIC_CONTRACTS, render_schemas

REPO_SCHEMAS = Path(__file__).resolve().parents[3] / "schemas"


def test_every_contract_renders_valid_json() -> None:
    rendered = render_schemas()
    assert len(rendered) == len(PUBLIC_CONTRACTS)
    for text in rendered.values():
        assert json.loads(text)["$schema"].startswith("https://json-schema.org/")


def test_export_then_check(tmp_path: Path) -> None:
    runner = CliRunner()
    assert (
        runner.invoke(app, ["schema", "export", "--out", str(tmp_path), "--check"]).exit_code == 1
    )
    assert runner.invoke(app, ["schema", "export", "--out", str(tmp_path)]).exit_code == 0
    assert (
        runner.invoke(app, ["schema", "export", "--out", str(tmp_path), "--check"]).exit_code == 0
    )


def test_checked_in_schemas_are_fresh() -> None:
    result = CliRunner().invoke(app, ["schema", "export", "--out", str(REPO_SCHEMAS), "--check"])
    assert result.exit_code == 0, result.output
