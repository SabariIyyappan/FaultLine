"""Compare two checkpoints, and keep old failures out."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from faultline.cli._shared import (
    DEFAULT_STORE,
    StackOption,
    StoreOption,
    app,
    explain_refusal,
    installed_stack,
    read_file,
    stack_with_checkpoint,
)

if TYPE_CHECKING:
    from faultline.stacks import Stack


@app.command()
def verify(
    plan_file: Annotated[Path, typer.Argument(help="Plan from `faultline repair plan`.")],
    checkpoint: Annotated[str, typer.Option(help="The new checkpoint: a path or Hub ID.")],
    store: StoreOption = DEFAULT_STORE,
    lineage: Annotated[
        Path | None, typer.Option(help="lineage.json of the training data, if any.")
    ] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Continue an interrupted run.")] = False,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
) -> None:
    """Compare the old and the new checkpoint on the same episodes. What it means is up to you."""
    from faultline.journal import JournalMismatchError
    from faultline.repair import VerificationError, verify_repair
    from faultline.schema import RepairLineage, RepairPlan
    from faultline.store.index import CapsuleStore

    plan = read_file(plan_file, RepairPlan, "faultline repair plan")
    source = read_file(lineage, RepairLineage, "faultline repair prepare") if lineage else None
    stacks: list[Stack] = []
    try:
        stacks.append(installed_stack(plan.stack))
        stacks.append(stack_with_checkpoint(plan.stack, checkpoint))
        with CapsuleStore(store) as capsule_store:
            report, _ = verify_repair(
                plan,
                stacks[0],
                stacks[1],
                capsule_store,
                lineage=source,
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except (VerificationError, JournalMismatchError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        for loaded in stacks:
            loaded.close()
    if out is not None:
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    for g in report.groups:
        clear = "clearly better" if g.improved else "clearly worse" if g.worse else "not clear"
        typer.echo(
            f"  {g.name:<24} failed {g.base_failures:>3} -> {g.repaired_failures:<3} of {g.pairs}  "
            f"{clear}  (change {g.change:+.0%}, 95% CI {g.change_low:+.0%} to {g.change_high:+.0%})"
        )
        for word, episodes in (("fixed", g.fixed_episodes), ("newly broken", g.broken_episodes)):
            if episodes:
                typer.echo(f"  {'':<24} {word}: episodes {', '.join(map(str, episodes))}")
    typer.echo("If this is good enough for you, record it with `faultline accept <case>`.")


@app.command()
def accept(
    ref: Annotated[str, typer.Argument(help="Regression case: name, ID, or unique prefix.")],
    note: Annotated[str | None, typer.Option(help="Why the team accepts it.")] = None,
    store: StoreOption = DEFAULT_STORE,
) -> None:
    """Record that your team accepts the latest repair of a case. `gate` then guards it."""
    from faultline.repair import AcceptError, accept_fix
    from faultline.store.index import CapsuleStore

    with CapsuleStore(store) as capsule_store, explain_refusal():
        try:
            g = accept_fix(capsule_store, ref, note=note)
        except AcceptError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error
    typer.echo(f"accepted: failed {g.base_failures} -> {g.repaired_failures} of {g.pairs}")
    if not g.improved:
        typer.echo("Warning: this improvement may be chance; the gate may not be able to tell.")


@app.command()
def gate(
    stack: StackOption,
    checkpoint: Annotated[str, typer.Option(help="The checkpoint to judge: a path or Hub ID.")],
    reference: Annotated[
        str | None,
        typer.Option(help="Checkpoint for the clean comparison. Default: the stack's own."),
    ] = None,
    store: StoreOption = DEFAULT_STORE,
    clean_episodes: Annotated[int, typer.Option(min=1, help="Pairs of clean episodes.")] = 40,
    clean_limit: Annotated[
        float | None,
        typer.Option(help="Largest accepted loss on clean episodes, e.g. 0.1. Default: report it."),
    ] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Continue an interrupted run.")] = False,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
    markdown: Annotated[
        Path | None, typer.Option(help="Append a short Markdown summary to this file.")
    ] = None,
) -> None:
    """Check that a checkpoint brings back no fixed failure.

    Exits with 0 if it passed, 1 if it is blocked, 2 on wrong use, and 3 if the gate cannot tell.
    """
    from faultline.gate import GateError, render_markdown, run_gate
    from faultline.journal import JournalMismatchError
    from faultline.schema import GateRule, GateVerdict
    from faultline.store.index import CapsuleStore

    stacks: list[Stack] = []
    try:
        stacks.append(stack_with_checkpoint(stack, checkpoint))
        stacks.append(stack_with_checkpoint(stack, reference))
        new, old = (loaded.policy.identity() for loaded in stacks)
        if new == old and new.checkpoint != checkpoint:
            raise GateError(
                f"stack {stack!r} loaded {new.checkpoint!r} instead of {checkpoint!r}; its policy "
                "must read FAULTLINE_POLICY_CHECKPOINT"
            )
        with CapsuleStore(store) as capsule_store:
            report, _ = run_gate(
                stacks[0],
                stacks[1],
                capsule_store,
                rule=GateRule(clean_episodes=clean_episodes, clean_limit=clean_limit),
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except (GateError, JournalMismatchError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    except typer.Exit:
        raise
    except Exception as error:
        # Python would exit with 1, which means "blocked" here.
        traceback.print_exc()
        raise typer.Exit(code=2) from error
    finally:
        for loaded in stacks:
            loaded.close()
    if out is not None:
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if markdown is not None:
        with markdown.open("a", encoding="utf-8") as handle:
            handle.write(render_markdown(report))
    typer.echo(f"Gate: {report.verdict.value.replace('_', ' ')}")
    for case in report.cases:
        typer.echo(f"  {case.name:<24} {case.reason}")
        for note in case.notes:
            typer.echo(f"  {'':<24} changed since the fix: {note}")
    if not report.cases:
        typer.echo("  no fixed case to test; verify and accept a repair first")
    typer.echo(f"  {'clean episodes':<24} {report.clean.reason}")
    for other in report.not_run:
        typer.echo(f"  {other.name:<24} not run: {other.reason}")
    code = {GateVerdict.PASSED: 0, GateVerdict.BLOCKED: 1, GateVerdict.CANNOT_TELL: 3}
    raise typer.Exit(code=code[report.verdict])
