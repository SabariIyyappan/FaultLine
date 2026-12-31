"""Turn a named failure into training data."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from faultline.cli._shared import (
    DEFAULT_STORE,
    StoreOption,
    installed_stack,
    read_file,
    repair_app,
    resolve_stack_name,
)

if TYPE_CHECKING:
    from faultline.schema import PerturbationPoint
    from faultline.stacks import Stack


def _parse_ranges(items: list[str]) -> dict[str, tuple[float, float]]:
    ranges: dict[str, tuple[float, float]] = {}
    for item in items:
        name, _, bounds = item.partition("=")
        low, sep, high = bounds.partition(":")
        try:
            ranges[name.strip()] = (float(low), float(high))
        except ValueError:
            sep = ""
        if not sep:
            raise ValueError(f"expected AXIS=LOW:HIGH, got {item!r}")
    return ranges


@repair_app.command("plan")
def repair_plan(
    refs: Annotated[list[str], typer.Argument(help="Promoted capsules to fix.")],
    out: Annotated[Path, typer.Option(help="Write the plan here.")],
    train: Annotated[
        list[str], typer.Option(help="Range repair data may use, AXIS=LOW:HIGH; repeatable.")
    ],
    held_out: Annotated[
        list[str] | None,
        typer.Option(help="Condition kept out of training, NAME:AXIS=VALUE[,AXIS=VALUE]."),
    ] = None,
    clean_fraction: Annotated[float, typer.Option(help="Share of unchanged examples.")] = 0.5,
    episodes: Annotated[int, typer.Option(min=1, help="Paired episodes per group.")] = 40,
    store: StoreOption = DEFAULT_STORE,
    stack: Annotated[str | None, typer.Option(help="Override the capsules' stack.")] = None,
) -> None:
    """Choose the failures to fix and the range of conditions the training data may cover."""
    from faultline.campaign import parse_perturbations
    from faultline.ids import content_id
    from faultline.repair import RepairPlanError, make_plan
    from faultline.store.index import CapsuleStore

    loaded: Stack | None = None
    try:
        points: dict[str, PerturbationPoint] = {}
        for item in held_out or []:
            name, sep, values = item.partition(":")
            point = parse_perturbations(values.split(",")) if sep else None
            if point is None:
                raise ValueError(f"expected NAME:AXIS=VALUE, got {item!r}")
            points[name] = point
        ranges = _parse_ranges(train)
        with CapsuleStore(store) as capsule_store:
            source = capsule_store.get(refs[0]).manifest.source.stack
            loaded = installed_stack(resolve_stack_name(source, stack))
            plan = make_plan(
                loaded,
                capsule_store,
                refs,
                ranges=ranges,
                held_out=points,
                clean_fraction=clean_fraction,
                episodes=episodes,
            )
    except (RepairPlanError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        if loaded is not None:
            loaded.close()
    out.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(
        f"plan {content_id(plan)[:12]}: {len(plan.targets)} capsules, {episodes} pairs a group"
    )


@repair_app.command("prepare")
def repair_prepare(
    plan_file: Annotated[Path, typer.Argument(help="Plan from `faultline repair plan`.")],
    out: Annotated[Path, typer.Option(help="Directory for the training data.")],
) -> None:
    """Make training data that stays within the plan."""
    from faultline.repair import PrepareError, prepare_data
    from faultline.schema import RepairPlan

    plan = read_file(plan_file, RepairPlan, "faultline repair plan")
    stack = installed_stack(plan.stack)
    try:
        if stack.demonstrations is None:
            raise PrepareError(
                f"Stack {plan.stack!r} does not say where its demonstrations are. Set "
                "`demonstrations` in its Stack; see "
                "https://sabariiyyappan.github.io/FaultLine/docs/guides/prepare-training-data/"
            )
        lineage = prepare_data(plan, stack.demonstrations, out)
    except PrepareError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        stack.close()
    typer.echo(
        f"{lineage.examples} examples in {out}: {lineage.settings['clean_episodes']} originals and "
        f"{lineage.settings['edited_episodes']} changed copies, from {lineage.source_data}"
    )


@repair_app.command("train")
def repair_train(
    plan_file: Annotated[Path, typer.Argument(help="Plan from `faultline repair plan`.")],
    data: Annotated[Path, typer.Option(help="Directory from `faultline repair prepare`.")],
    out: Annotated[Path, typer.Option(help="Directory for the new checkpoint.")],
) -> None:
    """Hand the data to the stack's trainer. Any other trainer works too; see `faultline verify`."""
    from faultline.schema import RepairPlan

    plan = read_file(plan_file, RepairPlan, "faultline repair plan")
    backend = installed_stack(plan.stack).repair
    if backend is None:
        typer.echo(
            f"Stack {plan.stack!r} has no trainer. Train a checkpoint yourself on the prepared data "
            "and compare it with `faultline verify`.",
            err=True,
        )
        raise typer.Exit(code=2)
    typer.echo(f"checkpoint: {backend.train(plan, data, out)}")
