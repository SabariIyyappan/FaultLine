"""Create and check the adapters of a stack."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from faultline.cli._shared import (
    DEFAULT_STORE,
    StackOption,
    StoreOption,
    adapter_app,
    installed_stack,
)

if TYPE_CHECKING:
    pass


@adapter_app.command("new")
def adapter_new(
    name: Annotated[str, typer.Argument(help="Stack name, such as my-robot.")],
    out: Annotated[Path, typer.Option(help="Folder to create the package in.")] = Path(),
) -> None:
    """Create a starter adapter package that already runs; replace it piece by piece."""
    from faultline.scaffold import create_adapter

    try:
        target = create_adapter(name, out)
    except (ValueError, FileExistsError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    typer.echo(f"created {target}")
    typer.echo("next:")
    typer.echo(f"  pip install -e {target}")
    typer.echo(f"  faultline adapter check --stack {name}")
    typer.echo("then replace env.py and policy.py; see")
    typer.echo("https://sabariiyyappan.github.io/FaultLine/docs/guides/connect-your-stack/")


@adapter_app.command("check")
def adapter_check(
    stack: StackOption,
    store: StoreOption = DEFAULT_STORE,
    seed: Annotated[int, typer.Option(help="Seed of the probe rollouts.")] = 7,
    init: Annotated[str | None, typer.Option(help="Initial state id; default the first.")] = None,
    steps: Annotated[int, typer.Option(min=2, help="Steps per probe rollout.")] = 24,
    calibration: Annotated[
        str, typer.Option(help="Calibration ID, 'latest' for the stack, or 'none'.")
    ] = "none",
    save: Annotated[
        bool, typer.Option(help="Store the report; capture then uses the measured set.")
    ] = True,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
) -> None:
    """Measure what a stack's adapters actually do. Exits non-zero on any failed check."""
    from faultline.conformance import HINTS, AdapterContractError, check_adapters
    from faultline.store.index import CapsuleStore

    loaded = installed_stack(stack)
    with CapsuleStore(store) as capsule_store:
        cal = None
        if calibration == "latest":
            latest = capsule_store.latest_calibration(stack)
            cal = latest[1] if latest else None
        elif calibration != "none":
            cal = capsule_store.get_calibration(calibration)
        try:
            report = check_adapters(
                loaded.env,
                loaded.policy,
                oracles=loaded.oracles,
                stack_name=stack,
                seed=seed,
                initial_state_id=init
                or (loaded.initial_state_ids[0] if loaded.initial_state_ids else None),
                steps=steps,
                calibration=cal,
            )
        except AdapterContractError as error:
            typer.echo(f"{stack}: {error}", err=True)
            raise typer.Exit(code=1) from error
        loaded.close()
        ref = capsule_store.save_conformance(report) if save and report.passed else None
    if out is not None:
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    marks = {"pass": "ok  ", "fail": "FAIL", "warn": "warn", "skip": "skip"}
    for check in report.checks:
        typer.echo(f"  {marks[check.status.value]} {check.name:<26} {check.detail}")
        if check.status.value == "fail" and check.name in HINTS:
            typer.echo(f"       likely cause: {HINTS[check.name]}")
    measured = report.measured
    flags = {
        **{f"env.{k}": v for k, v in measured.env.model_dump().items()},
        **{f"policy.{k}": v for k, v in measured.policy.model_dump().items()},
    }
    typer.echo("measured capabilities: " + ", ".join(k for k, v in flags.items() if v))
    if not report.passed:
        typer.echo(f"{stack}: conformance FAILED", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"{stack}: conformance passed" + (f" (report {ref[:12]})" if ref else ""))
