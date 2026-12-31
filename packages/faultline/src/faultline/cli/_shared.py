"""What the commands share: the app itself, common options, and clear error messages."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, TypeVar

import typer
from pydantic import BaseModel, ValidationError
from typer.core import TyperGroup

if TYPE_CHECKING:
    from faultline.schema import PerturbationPoint
    from faultline.stacks import Stack

_M = TypeVar("_M", bound=BaseModel)


class _Commands(TyperGroup):
    """Say in one line what is wrong with a capsule, in every command, instead of a traceback."""

    def invoke(self, ctx: Any) -> Any:
        from faultline.store.errors import CapsuleError

        try:
            return super().invoke(ctx)
        except CapsuleError as error:
            # Two of these are KeyErrors, whose str() adds quotes.
            typer.echo(error.args[0] if error.args else str(error), err=True)
            raise typer.Exit(code=2) from error


app = typer.Typer(
    name="faultline",
    cls=_Commands,
    help="Capture, replay, and diagnose robot-policy failures as capsules.",
    no_args_is_help=True,
    add_completion=False,
)
schema_app = typer.Typer(help="Work with the public JSON Schemas.", no_args_is_help=True)
adapter_app = typer.Typer(
    help="Verify adapters against FaultLine's contracts.", no_args_is_help=True
)
app.add_typer(adapter_app, name="adapter")
repair_app = typer.Typer(
    help="Plan a repair, make its training data, and train.", no_args_is_help=True
)
app.add_typer(repair_app, name="repair")
app.add_typer(schema_app, name="schema")

DEFAULT_STORE = Path(os.environ.get("FAULTLINE_STORE", ".faultline"))


def _usable_store(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise typer.BadParameter(f"cannot create {path}: {error.strerror}") from error
    return path


StoreOption = Annotated[
    Path,
    typer.Option(
        "--store",
        help="Capsule store directory (env: FAULTLINE_STORE).",
        callback=_usable_store,
    ),
]
StackOption = Annotated[str, typer.Option("--stack", help="Installed stack name.")]
PerturbOption = Annotated[
    list[str] | None,
    typer.Option("--perturb", "-p", help="Perturbation NAME=VALUE; repeatable."),
]


def read_file(path: Path, model: type[_M], source: str) -> _M:
    """Read a JSON file that ``source`` wrote, or explain why that is not possible."""
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as error:
        reason = f"cannot read {path}: {error.strerror}"
    except ValueError as error:
        reason = f"{path} is not a file from `{source}`"
        if isinstance(error, ValidationError):
            first = error.errors()[0]
            place = ".".join(str(part) for part in first["loc"])
            reason += f" ({place}: {first['msg']})" if place else f" ({first['msg']})"
    typer.echo(reason, err=True)
    raise typer.Exit(code=2)


def perturbation_point(stack: Stack, items: list[str]) -> PerturbationPoint | None:
    """The ``-p`` options as a point that the stack accepts."""
    from faultline.campaign import parse_perturbations

    try:
        point = parse_perturbations(items)
        space = stack.env.perturbation_space()
        if point is not None and space is not None:
            space.validate_point(point)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    return point


@app.callback()
def main() -> None:
    """FaultLine command-line interface."""


def installed_stack(name: str) -> Stack:
    from faultline.stacks import available_stacks, load_stack

    if name not in available_stacks():
        known = ", ".join(available_stacks()) or "none"
        typer.echo(
            f"Stack {name!r} is not installed (installed: {known}). Install its package into this "
            "Python environment, or create one with 'faultline adapter new'.",
            err=True,
        )
        raise typer.Exit(code=2)
    return load_stack(name)


def stack_with_checkpoint(name: str, checkpoint: str | None) -> Stack:
    """The stack with another checkpoint, through the variable stacks read it from."""
    if checkpoint is None:
        return installed_stack(name)
    variables = ("FAULTLINE_POLICY_CHECKPOINT", "FAULTLINE_POLICY_REVISION")
    before = {v: os.environ.pop(v, None) for v in variables}
    os.environ[variables[0]] = checkpoint
    try:
        return installed_stack(name)
    finally:
        for variable, value in before.items():
            os.environ.pop(variable, None)
            if value is not None:
                os.environ[variable] = value


def resolve_stack_name(capsule_stack: str | None, override: str | None) -> str:
    name = override or capsule_stack
    if not name:
        typer.echo("Capsule does not record its stack; pass --stack.", err=True)
        raise typer.Exit(code=2)
    return name


@contextmanager
def explain_refusal() -> Generator[None, None, None]:
    """Print why a capsule cannot be replayed or rerun instead of a traceback."""
    from faultline.replay import UnsupportedReplayError

    try:
        yield
    except UnsupportedReplayError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
