"""Decide whether a failure is more than chance, and what it needs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from pydantic import ValidationError

from faultline.cli._shared import (
    DEFAULT_STORE,
    StackOption,
    StoreOption,
    app,
    explain_refusal,
    installed_stack,
    resolve_stack_name,
)

if TYPE_CHECKING:
    from faultline.stacks import Stack


@app.command()
def baseline(
    stack: StackOption,
    store: StoreOption = DEFAULT_STORE,
    episodes: Annotated[int, typer.Option(min=1, help="Number of clean episodes.")] = 50,
    seed: Annotated[
        int, typer.Option(help="Seed of the first episode; keep it apart from capture seeds.")
    ] = 1_000_000,
    max_steps: Annotated[int | None, typer.Option(help="Override the step budget.")] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Continue an interrupted run.")] = False,
) -> None:
    """Measure how often the policy fails clean episodes, for `faultline validate`."""
    from faultline.journal import JournalMismatchError
    from faultline.store.index import CapsuleStore
    from faultline.validation import measure_baseline

    loaded = installed_stack(stack)
    try:
        with CapsuleStore(store) as capsule_store:
            result = measure_baseline(
                loaded,
                capsule_store,
                episodes=episodes,
                base_seed=seed,
                max_steps=max_steps,
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
            ref = capsule_store.save_baseline(result)
    except JournalMismatchError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        loaded.close()
    typer.echo(f"baseline {ref[:12]}: {result.failures}/{result.episodes} clean episodes failed")
    for mode, count in sorted(result.failure_modes.items()):
        typer.echo(f"  {mode:<18} {count}/{result.episodes}")


@app.command()
def validate(
    refs: Annotated[list[str], typer.Argument(help="Capsule IDs, unique prefixes, or aliases.")],
    store: StoreOption = DEFAULT_STORE,
    stack: Annotated[str | None, typer.Option(help="Override the capsules' stack.")] = None,
    baseline: Annotated[
        str, typer.Option(help="Baseline ID, or 'latest' for the stack.")
    ] = "latest",
    alpha: Annotated[float, typer.Option(help="Chance of a false verdict per capsule.")] = 0.05,
    margin: Annotated[float, typer.Option(help="How far above the clean rate it must be.")] = 0.10,
    look: Annotated[
        list[int] | None,
        typer.Option(help="Attempts at which to decide; repeatable. Default 5, 10, 20, 40."),
    ] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Continue an interrupted run.")] = False,
    out: Annotated[Path | None, typer.Option(help="Write the JSON reports here.")] = None,
) -> None:
    """Rerun failures with fresh noise and decide which ones are more than chance."""

    from faultline.journal import JournalMismatchError
    from faultline.schema import ValidationRule
    from faultline.store.index import CapsuleStore
    from faultline.validation import NotValidatableError, require_validatable, validate_capsules

    try:
        rule = ValidationRule(
            alpha=alpha, margin=margin, **({"looks": tuple(look)} if look else {})
        )
    except ValidationError as error:
        typer.echo("; ".join(e["msg"] for e in error.errors()), err=True)
        raise typer.Exit(code=2) from error
    loaded: Stack | None = None
    try:
        with CapsuleStore(store) as capsule_store, explain_refusal():
            capsules = [capsule_store.get(ref) for ref in refs]
            names = {resolve_stack_name(c.manifest.source.stack, stack) for c in capsules}
            if len(names) != 1:
                raise NotValidatableError(f"capsules come from several stacks: {sorted(names)}")
            name = names.pop()
            if baseline == "latest":
                found = capsule_store.latest_baseline(name)
                if found is None:
                    raise NotValidatableError(
                        f"no baseline for {name!r}; run `faultline baseline --stack {name}` first"
                    )
                baseline_ref, reference = found
            else:
                baseline_ref, reference = baseline, capsule_store.get_baseline(baseline)
            require_validatable(capsule_store, capsules)  # before loading a stack
            loaded = installed_stack(name)
            reports = validate_capsules(
                loaded,
                capsule_store,
                capsules,
                baseline=reference,
                baseline_ref=baseline_ref,
                rule=rule,
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except (NotValidatableError, JournalMismatchError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        if loaded is not None:
            loaded.close()
    if out is not None:
        body = ",\n".join(r.model_dump_json(indent=2) for r in reports)
        out.write_text(f"[\n{body}\n]\n", encoding="utf-8")
    for report in reports:
        typer.echo(f"{report.capsule_id[:12]}  {report.verdict.value}: {report.summary}")


@app.command()
def minimize(
    ref: Annotated[str, typer.Argument(help="Confirmed capsule: ID, unique prefix, or alias.")],
    store: StoreOption = DEFAULT_STORE,
    stack: Annotated[str | None, typer.Option(help="Override the capsule's stack.")] = None,
    baseline: Annotated[
        str, typer.Option(help="Baseline ID, or 'latest' for the stack.")
    ] = "latest",
    budget: Annotated[int, typer.Option(min=1, help="Most reruns the search may use.")] = 200,
    halvings: Annotated[int, typer.Option(min=0, help="Halving steps per remaining axis.")] = 3,
    resume: Annotated[bool, typer.Option("--resume", help="Continue an interrupted run.")] = False,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
) -> None:
    """Find the smallest perturbation that still causes a confirmed failure."""
    from faultline.journal import JournalMismatchError
    from faultline.minimization import NotMinimizableError, minimize_capsule, require_minimizable
    from faultline.store.index import CapsuleStore

    loaded: Stack | None = None
    try:
        with CapsuleStore(store) as capsule_store, explain_refusal():
            capsule = capsule_store.get(ref)
            require_minimizable(capsule_store, capsule)  # before loading a stack
            name = resolve_stack_name(capsule.manifest.source.stack, stack)
            if baseline == "latest":
                found = capsule_store.latest_baseline(name)
                if found is None:
                    raise NotMinimizableError(
                        f"no baseline for {name!r}; run `faultline baseline --stack {name}` first"
                    )
                baseline_ref, reference = found
            else:
                baseline_ref, reference = baseline, capsule_store.get_baseline(baseline)
            loaded = installed_stack(name)
            report, _ = minimize_capsule(
                loaded,
                capsule_store,
                capsule,
                baseline=reference,
                baseline_ref=baseline_ref,
                budget=budget,
                halvings=halvings,
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except (NotMinimizableError, JournalMismatchError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        if loaded is not None:
            loaded.close()
    if out is not None:
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(f"{report.capsule_id[:12]}  {report.status.value}: {report.summary}")
    if report.child_id is not None:
        typer.echo(f"smaller condition: {report.child_id[:12]}")


@app.command()
def promote(
    ref: Annotated[str, typer.Argument(help="Confirmed capsule: ID, unique prefix, or alias.")],
    name: Annotated[str, typer.Option(help="Name of the regression case.")],
    store: StoreOption = DEFAULT_STORE,
) -> None:
    """Turn a confirmed capsule into a named regression case."""
    from faultline.promotion import PromotionError, promote_capsule
    from faultline.store.index import CapsuleStore

    with CapsuleStore(store) as capsule_store, explain_refusal():
        try:
            capsule_id = promote_capsule(capsule_store, ref, name)
        except (PromotionError, ValueError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error
    typer.echo(f"{capsule_id[:12]}  promoted as {name}")


@app.command()
def retire(
    ref: Annotated[str, typer.Argument(help="Capsule ID, unique prefix, or alias.")],
    reason: Annotated[str, typer.Option(help="Why it is no longer needed.")],
    store: StoreOption = DEFAULT_STORE,
) -> None:
    """Take a capsule out of use as a regression case, with a reason."""
    from faultline.schema import InvalidTransitionError, LifecycleState
    from faultline.store.index import CapsuleStore

    with CapsuleStore(store) as capsule_store, explain_refusal():
        try:
            capsule_store.transition(
                ref,
                LifecycleState.RETIRED,
                actor="faultline retire",
                evidence={"summary": reason},
            )
        except InvalidTransitionError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error
    typer.echo(f"{ref}  retired: {reason}")
