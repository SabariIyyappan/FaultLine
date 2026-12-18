"""Command-line interface for FaultLine."""

from __future__ import annotations

import typer

from faultline import __version__

app = typer.Typer(
    name="faultline",
    help="Capture, replay, and diagnose robot-policy failures as capsules.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """FaultLine command-line interface."""


@app.command()
def version() -> None:
    """Print the FaultLine version."""
    typer.echo(__version__)
