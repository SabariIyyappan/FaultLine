"""Run a stack, save its failures, and see what was saved."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Annotated

import typer

from faultline.cli._shared import (
    DEFAULT_STORE,
    PerturbOption,
    StackOption,
    StoreOption,
    app,
    installed_stack,
    perturbation_point,
)

if TYPE_CHECKING:
    pass


@app.command()
def stacks() -> None:
    """List installed robot stacks."""
    from faultline.stacks import available_stacks

    for name in available_stacks():
        typer.echo(name)


@app.command()
def capture(
    stack: StackOption,
    store: StoreOption = DEFAULT_STORE,
    episodes: Annotated[int, typer.Option(min=1, help="Number of episodes.")] = 10,
    seed: Annotated[int, typer.Option(help="Seed of the first episode.")] = 0,
    perturb: PerturbOption = None,
    init: Annotated[
        list[str] | None,
        typer.Option(help="Initial state id; repeatable. Default: cycle all of the stack's."),
    ] = None,
    max_steps: Annotated[int | None, typer.Option(help="Override the step budget.")] = None,
    ring_chunks: Annotated[int | None, typer.Option(help="Keep only the last N chunks.")] = None,
    all_episodes: Annotated[bool, typer.Option("--all", help="Also persist successes.")] = False,
    eval_id: Annotated[str | None, typer.Option(help="Evaluation id; default random.")] = None,
) -> None:
    """Run episodes on a stack and capture flagged rollouts as capsules."""
    from faultline.campaign import episode_specs
    from faultline.capture import CaptureSession, describe_adapters
    from faultline.conformance import report_applies
    from faultline.ids import short_id
    from faultline.rollout import rollout
    from faultline.store.index import CapsuleStore

    loaded = installed_stack(stack)
    point = perturbation_point(loaded, perturb or [])
    specs = episode_specs(
        count=episodes,
        base_seed=seed,
        max_steps=max_steps or loaded.max_steps,
        initial_state_ids=init or list(loaded.initial_state_ids),
        point=point,
    )
    run_id = eval_id or f"eval-{uuid.uuid4().hex[:12]}"
    with CapsuleStore(store) as capsule_store:
        capabilities = None
        conformance = capsule_store.latest_conformance(stack)
        if conformance is not None and report_applies(conformance[1], loaded.env, loaded.policy):
            capabilities = conformance[1].measured
            typer.echo(f"using measured capabilities from conformance report {conformance[0][:12]}")
        else:
            typer.echo(
                "using declared capabilities; run 'faultline adapter check' to measure them",
                err=True,
            )
        session = CaptureSession(
            describe_adapters(loaded.env, loaded.policy, capabilities),
            loaded.oracles,
            store=capsule_store,
            ring_chunks=ring_chunks,
            persist_all=all_episodes,
            stack_name=stack,
        )
        for number, spec in enumerate(specs, start=1):
            result = rollout(loaded.env, loaded.policy, spec, session, eval_id=run_id)
            typer.echo(
                f"episode {number}/{len(specs)}: {result.termination_reason} "
                f"after {result.steps} steps",
                err=True,
            )
    loaded.close()

    successes = sum(r.success for r in session.results)
    typer.echo(f"{run_id}: {successes}/{len(session.results)} episodes succeeded")
    for result in session.results:
        if result.capsule is None:
            continue
        mode = result.capsule.manifest.outcome.failure_mode or "-"
        typer.echo(
            f"  {short_id(result.capsule.capsule_id)}  {result.episode_id}  "
            f"{'success' if result.success else 'FAIL'}  {mode}"
        )


@app.command("list")
def list_capsules(
    store: StoreOption = DEFAULT_STORE,
    state: Annotated[str | None, typer.Option(help="Filter by lifecycle state.")] = None,
    limit: Annotated[int, typer.Option(min=1, help="Most capsules to list.")] = 50,
) -> None:
    """List capsules in the store."""
    from faultline.ids import short_id
    from faultline.schema import LifecycleState
    from faultline.store.index import CapsuleStore

    try:
        wanted = LifecycleState(state) if state else None
    except ValueError as error:
        known = ", ".join(s.value for s in LifecycleState)
        typer.echo(f"no state {state!r}. The states are: {known}", err=True)
        raise typer.Exit(code=2) from error
    with CapsuleStore(store) as capsule_store:
        rows = capsule_store.list(state=wanted, limit=limit)
    for row in rows:
        typer.echo(
            f"{short_id(row.capsule_id)}  {row.state.value:<10} {row.task:<14} "
            f"{'success' if row.success else 'FAIL':<8} {row.failure_mode or '-'}"
        )


@app.command()
def show(
    ref: Annotated[str, typer.Argument(help="Capsule ID, unique prefix, or alias.")],
    store: StoreOption = DEFAULT_STORE,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full manifest.")] = False,
) -> None:
    """Show a capsule: identity, outcome, lifecycle, and reproduction attempts."""
    from faultline.store.index import CapsuleStore

    with CapsuleStore(store) as capsule_store:
        capsule = capsule_store.get(ref)
        if as_json:
            typer.echo(capsule.manifest.model_dump_json(indent=2))
            return
        m = capsule.manifest
        point = m.perturbation_point.values if m.perturbation_point else {}
        typer.echo(f"capsule   {capsule.capsule_id}")
        typer.echo(f"state     {capsule_store.state(ref).value}")
        typer.echo(f"policy    {m.policy.name} ({m.policy.checkpoint})")
        typer.echo(f"env       {m.env.benchmark}/{m.env.task} init={m.episode.initial_state_id}")
        seed = "not recorded" if m.episode.seed is None else m.episode.seed
        typer.echo(f"episode   seed={seed} steps={m.outcome.episode_length}")
        typer.echo(f"perturb   {json.dumps(point, sort_keys=True)}")
        typer.echo(
            f"outcome   {'success' if m.outcome.success else 'failure'}: {m.outcome.failure_mode}"
        )
        for transition in capsule_store.history(ref):
            typer.echo(
                f"history   {transition.at} {transition.to_state.value} by {transition.actor}"
            )
            summary = transition.evidence.get("summary")
            if summary:
                typer.echo(f"          {summary}")
        for attempt in capsule_store.attempts(ref):
            typer.echo(
                f"attempt   {attempt.kind.value}: {attempt.level.value} "
                f"({attempt.failure_mode_reproductions}/{attempt.attempts})"
            )
