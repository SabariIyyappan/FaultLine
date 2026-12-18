"""Command-line interface for FaultLine."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from faultline import __version__

app = typer.Typer(
    name="faultline",
    help="Capture, replay, and diagnose robot-policy failures as capsules.",
    no_args_is_help=True,
    add_completion=False,
)
schema_app = typer.Typer(help="Work with the public JSON Schemas.", no_args_is_help=True)
app.add_typer(schema_app, name="schema")


@app.callback()
def main() -> None:
    """FaultLine command-line interface."""


@app.command()
def version() -> None:
    """Print the FaultLine version."""
    typer.echo(__version__)


@schema_app.command("export")
def schema_export(
    out: Annotated[Path, typer.Option(help="Directory to write schemas to.")] = Path("schemas"),
    check: Annotated[
        bool, typer.Option("--check", help="Fail if checked-in schemas are stale.")
    ] = False,
) -> None:
    """Generate JSON Schemas for the public contracts."""
    from faultline.schema.export import stale_schemas, write_schemas

    if check:
        stale = stale_schemas(out)
        if stale:
            typer.echo(
                f"Stale schemas: {', '.join(stale)}. Run `faultline schema export`.", err=True
            )
            raise typer.Exit(code=1)
        typer.echo("Schemas are up to date.")
        return
    for path in write_schemas(out):
        typer.echo(f"wrote {path}")
