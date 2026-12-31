"""FaultLine itself: its version and file formats."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from faultline import __version__
from faultline.cli._shared import app, schema_app

if TYPE_CHECKING:
    pass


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
