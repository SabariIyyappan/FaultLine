"""Command-line interface for FaultLine."""

from __future__ import annotations

import json
import math
import os
import traceback
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, TypeVar

import typer
from pydantic import BaseModel, ValidationError
from typer.core import TyperGroup

from faultline import __version__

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
bench_app = typer.Typer(help="Measure FaultLine's own overhead.", no_args_is_help=True)
experiment_app = typer.Typer(help="Run FaultLine's evidence experiments.", no_args_is_help=True)
app.add_typer(experiment_app, name="experiment")
adapter_app = typer.Typer(
    help="Verify adapters against FaultLine's contracts.", no_args_is_help=True
)
app.add_typer(adapter_app, name="adapter")
repair_app = typer.Typer(
    help="Plan a repair, make its training data, and train.", no_args_is_help=True
)
app.add_typer(repair_app, name="repair")
app.add_typer(schema_app, name="schema")
app.add_typer(bench_app, name="bench")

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


def _read_file(path: Path, model: type[_M], source: str) -> _M:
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


def _perturbation_point(stack: Stack, items: list[str]) -> PerturbationPoint | None:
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


def _load_stack(name: str) -> Stack:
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


def _load_with_checkpoint(name: str, checkpoint: str | None) -> Stack:
    """The stack with another checkpoint, through the variable stacks read it from."""
    if checkpoint is None:
        return _load_stack(name)
    variables = ("FAULTLINE_POLICY_CHECKPOINT", "FAULTLINE_POLICY_REVISION")
    before = {v: os.environ.pop(v, None) for v in variables}
    os.environ[variables[0]] = checkpoint
    try:
        return _load_stack(name)
    finally:
        for variable, value in before.items():
            os.environ.pop(variable, None)
            if value is not None:
                os.environ[variable] = value


@app.command()
def version() -> None:
    """Print the FaultLine version."""
    typer.echo(__version__)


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

    loaded = _load_stack(stack)
    point = _perturbation_point(loaded, perturb or [])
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


def _stack_for(capsule_stack: str | None, override: str | None) -> str:
    name = override or capsule_stack
    if not name:
        typer.echo("Capsule does not record its stack; pass --stack.", err=True)
        raise typer.Exit(code=2)
    return name


@contextmanager
def _explain_refusal() -> Generator[None, None, None]:
    """Print why a capsule cannot be replayed or rerun instead of a traceback."""
    from faultline.replay import UnsupportedReplayError

    try:
        yield
    except UnsupportedReplayError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error


@app.command()
def replay(
    ref: Annotated[str, typer.Argument(help="Capsule ID, unique prefix, or alias.")],
    store: StoreOption = DEFAULT_STORE,
    stack: Annotated[str | None, typer.Option(help="Override the capsule's stack.")] = None,
    record: Annotated[bool, typer.Option(help="Record the attempt in the store.")] = True,
) -> None:
    """Action replay: restore the scene and feed back the recorded actions."""
    from faultline.replay import action_replay, require_action_replay
    from faultline.store.index import CapsuleStore

    with CapsuleStore(store) as capsule_store, _explain_refusal():
        capsule = capsule_store.get(ref)
        require_action_replay(capsule)  # before loading a stack, which may be slow
        loaded = _load_stack(_stack_for(capsule.manifest.source.stack, stack))
        outcome = action_replay(loaded.env, loaded.policy, capsule, oracles=loaded.oracles)
        loaded.close()
        if record:
            capsule_store.record_attempt(outcome.result)
    typer.echo(f"action replay: {outcome.result.level.value}")
    typer.echo(
        f"  outcome {'matched' if outcome.comparison.outcome_match else 'DIFFERED'}, "
        f"steps {outcome.comparison.replay_steps}/{outcome.comparison.original_steps}"
    )
    for check in outcome.comparison.env.values():
        status = "ok" if check.within_tolerance else f"exceeds at step {check.first_violation}"
        if math.isinf(check.max_error):
            status = (
                f"not recorded, or recorded with another shape, at step {check.first_violation}"
            )
        typer.echo(
            f"  {check.name:<14} max error {check.max_error:.3g} (tol {check.tolerance:g}) {status}"
        )


@app.command()
def rerun(
    ref: Annotated[str, typer.Argument(help="Capsule ID, unique prefix, or alias.")],
    store: StoreOption = DEFAULT_STORE,
    stack: Annotated[str | None, typer.Option(help="Override the capsule's stack.")] = None,
    attempts: Annotated[int, typer.Option("-n", min=1, help="Number of reruns.")] = 1,
    captured_noise: Annotated[
        bool,
        typer.Option("--captured-noise/--fresh-noise", help="Reuse the capsule's policy noise."),
    ] = True,
    seed_only: Annotated[
        bool, typer.Option("--seed-only", help="Baseline: rebuild from seed only.")
    ] = False,
    reference_rate: Annotated[
        float | None,
        typer.Option(
            help="Clean failure rate of the task; needed to claim statistical reproduction."
        ),
    ] = None,
    record: Annotated[bool, typer.Option(help="Record the attempt in the store.")] = True,
) -> None:
    """Policy rerun: let the policy act again on the captured condition."""
    from faultline.replay import policy_rerun, require_policy_rerun
    from faultline.store.index import CapsuleStore

    if seed_only:
        captured_noise = False
    with CapsuleStore(store) as capsule_store, _explain_refusal():
        capsule = capsule_store.get(ref)
        require_policy_rerun(capsule, seed_only=seed_only)
        loaded = _load_stack(_stack_for(capsule.manifest.source.stack, stack))
        outcome = policy_rerun(
            loaded.env,
            loaded.policy,
            capsule,
            attempts=attempts,
            captured_noise=captured_noise,
            seed_only=seed_only,
            reference_rate=reference_rate,
            oracles=loaded.oracles,
        )
        loaded.close()
        if record:
            capsule_store.record_attempt(outcome.result)
    result = outcome.result
    typer.echo(f"{result.kind.value}: {result.level.value}")
    typer.echo(
        f"  reproduced failure mode in {result.failure_mode_reproductions}/{result.attempts} "
        f"(95% CI {outcome.interval.low:.2f}-{outcome.interval.high:.2f})"
    )
    if captured_noise and result.failure_mode_reproductions < result.attempts:
        typer.echo(f"  not reproduced; `faultline diff {ref}` looks for the cause")


@app.command()
def calibrate(
    stack: StackOption,
    store: StoreOption = DEFAULT_STORE,
    episodes: Annotated[int, typer.Option(min=1, help="Known episodes to replay.")] = 5,
    seed: Annotated[int, typer.Option(help="Seed of the first episode.")] = 0,
    margin: Annotated[
        float, typer.Option(min=1.0, help="Tolerance = noise floor x margin.")
    ] = 10.0,
    min_tolerance: Annotated[
        float, typer.Option(min=0.0, help="Smallest tolerance for any channel.")
    ] = 0.0,
    verification_mode: Annotated[
        str, typer.Option(help="default, deterministic, or cpu.")
    ] = "default",
) -> None:
    """Measure per-channel noise floors on this platform and store tolerances."""
    from faultline.campaign import episode_specs
    from faultline.divergence import calibrate as run_calibration
    from faultline.schema import VerificationMode
    from faultline.store.index import CapsuleStore

    loaded = _load_stack(stack)
    specs = episode_specs(
        count=episodes,
        base_seed=seed,
        max_steps=loaded.max_steps,
        initial_state_ids=list(loaded.initial_state_ids),
        prefix="calibration",
    )
    calibration = run_calibration(
        loaded,
        specs,
        margin=margin,
        min_tolerance=min_tolerance,
        verification_mode=VerificationMode(verification_mode),
    )
    loaded.close()
    with CapsuleStore(store) as capsule_store:
        ref = capsule_store.save_calibration(calibration)
    typer.echo(f"calibration {ref[:12]} ({stack}, {episodes} episodes, margin {margin:g})")
    for name, channel in calibration.channels.items():
        typer.echo(
            f"  {name:<18} noise floor {channel.noise_floor:.3g}  tolerance {channel.tolerance:.3g}"
        )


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
    from faultline.experiments.journal import JournalMismatchError
    from faultline.store.index import CapsuleStore
    from faultline.validation import measure_baseline

    loaded = _load_stack(stack)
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
    from pydantic import ValidationError

    from faultline.experiments.journal import JournalMismatchError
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
        with CapsuleStore(store) as capsule_store, _explain_refusal():
            capsules = [capsule_store.get(ref) for ref in refs]
            names = {_stack_for(c.manifest.source.stack, stack) for c in capsules}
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
            loaded = _load_stack(name)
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
    from faultline.experiments.journal import JournalMismatchError
    from faultline.minimization import NotMinimizableError, minimize_capsule, require_minimizable
    from faultline.store.index import CapsuleStore

    loaded: Stack | None = None
    try:
        with CapsuleStore(store) as capsule_store, _explain_refusal():
            capsule = capsule_store.get(ref)
            require_minimizable(capsule_store, capsule)  # before loading a stack
            name = _stack_for(capsule.manifest.source.stack, stack)
            if baseline == "latest":
                found = capsule_store.latest_baseline(name)
                if found is None:
                    raise NotMinimizableError(
                        f"no baseline for {name!r}; run `faultline baseline --stack {name}` first"
                    )
                baseline_ref, reference = found
            else:
                baseline_ref, reference = baseline, capsule_store.get_baseline(baseline)
            loaded = _load_stack(name)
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

    with CapsuleStore(store) as capsule_store, _explain_refusal():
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

    with CapsuleStore(store) as capsule_store, _explain_refusal():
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
            loaded = _load_stack(_stack_for(source, stack))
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

    plan = _read_file(plan_file, RepairPlan, "faultline repair plan")
    stack = _load_stack(plan.stack)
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

    plan = _read_file(plan_file, RepairPlan, "faultline repair plan")
    backend = _load_stack(plan.stack).repair
    if backend is None:
        typer.echo(
            f"Stack {plan.stack!r} has no trainer. Train a checkpoint yourself on the prepared data "
            "and compare it with `faultline verify`.",
            err=True,
        )
        raise typer.Exit(code=2)
    typer.echo(f"checkpoint: {backend.train(plan, data, out)}")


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
    from faultline.experiments.journal import JournalMismatchError
    from faultline.repair import VerificationError, verify_repair
    from faultline.schema import RepairLineage, RepairPlan
    from faultline.store.index import CapsuleStore

    plan = _read_file(plan_file, RepairPlan, "faultline repair plan")
    source = _read_file(lineage, RepairLineage, "faultline repair prepare") if lineage else None
    stacks: list[Stack] = []
    try:
        stacks.append(_load_stack(plan.stack))
        stacks.append(_load_with_checkpoint(plan.stack, checkpoint))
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

    with CapsuleStore(store) as capsule_store, _explain_refusal():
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
    from faultline.experiments.journal import JournalMismatchError
    from faultline.gate import GateError, render_markdown, run_gate
    from faultline.schema import GateRule, GateVerdict
    from faultline.store.index import CapsuleStore

    stacks: list[Stack] = []
    try:
        stacks.append(_load_with_checkpoint(stack, checkpoint))
        stacks.append(_load_with_checkpoint(stack, reference))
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


@app.command()
def diff(
    ref: Annotated[str, typer.Argument(help="Capsule ID, unique prefix, or alias.")],
    store: StoreOption = DEFAULT_STORE,
    stack: Annotated[str | None, typer.Option(help="Override the capsule's stack.")] = None,
    mode: Annotated[str, typer.Option(help="policy_rerun or action_replay.")] = "policy_rerun",
    calibration: Annotated[
        str, typer.Option(help="Calibration ID, 'latest' for the stack, or 'none'.")
    ] = "latest",
    reset_check: Annotated[
        bool,
        typer.Option(help="Also check the environment's own reset, which a replay does not use."),
    ] = True,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
) -> None:
    """Replay a capsule and report where and why reproduction diverged."""
    from faultline.divergence import DiagnoseMode, diagnose
    from faultline.replay import require_action_replay, require_policy_rerun
    from faultline.store.index import CapsuleStore

    with CapsuleStore(store) as capsule_store, _explain_refusal():
        capsule = capsule_store.get(ref)
        if DiagnoseMode(mode) is DiagnoseMode.ACTION_REPLAY:
            require_action_replay(capsule)
        else:
            require_policy_rerun(capsule)
        stack_name = _stack_for(capsule.manifest.source.stack, stack)
        cal = None
        cal_ref: str | None = None
        if calibration == "latest":
            latest = capsule_store.latest_calibration(stack_name)
            if latest is not None:
                cal_ref, cal = latest
        elif calibration != "none":
            cal = capsule_store.get_calibration(calibration)
            cal_ref = calibration
    loaded = _load_stack(stack_name)
    with _explain_refusal():
        diagnosis = diagnose(
            loaded.env,
            loaded.policy,
            capsule,
            mode=DiagnoseMode(mode),
            calibration=cal,
            calibration_ref=cal_ref,
            check_reset=reset_check,
            oracles=loaded.oracles,
        )
    loaded.close()
    report = diagnosis.report
    if out is not None:
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if report.verdict is not None:
        typer.echo(f"Verdict: {report.verdict.value}")
    typer.echo(report.summary)
    typer.echo(f"  calibration: {cal_ref[:12] if cal_ref else 'none (declared tolerances)'}")
    for candidate in report.candidates[:8]:
        marker = "*" if candidate == report.confirmed else " "
        layer = candidate.layer.value if candidate.layer else "-"
        typer.echo(
            f" {marker} step {candidate.step:<4} {candidate.channel:<18} {layer:<20} "
            f"error {candidate.error:.3g} (tol {candidate.tolerance:g})"
        )
    if report.reset is not None:
        typer.echo(report.reset.summary)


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

    loaded = _load_stack(stack)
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


@bench_app.command("capture")
def bench_capture(
    stack: StackOption,
    episodes: Annotated[int, typer.Option(min=1, help="Number of episodes.")] = 20,
    seed: Annotated[int, typer.Option(help="Seed of the first episode.")] = 0,
    recorder: Annotated[
        bool, typer.Option("--recorder", help="Measure the recorder in a plain test loop.")
    ] = False,
) -> None:
    """Report capture overhead and bytes per capsule for a stack."""
    from faultline.bench import benchmark_capture, benchmark_recorder
    from faultline.campaign import episode_specs

    loaded = _load_stack(stack)
    specs = episode_specs(
        count=episodes,
        base_seed=seed,
        max_steps=loaded.max_steps,
        initial_state_ids=list(loaded.initial_state_ids),
    )
    result = benchmark_recorder(loaded, specs) if recorder else benchmark_capture(loaded, specs)
    loaded.close()
    typer.echo(f"episodes            {result.episodes}")
    typer.echo(f"baseline            {result.baseline_seconds:.2f}s")
    typer.echo(f"with capture        {result.capture_seconds:.2f}s")
    typer.echo(f"overhead            {result.overhead * 100:.1f}%")
    typer.echo(f"mean capsule size   {result.mean_capsule_bytes / 1024:.0f} KiB")


def _delays(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    try:
        low, high = (int(part) for part in text.split("-"))
    except ValueError as error:
        raise typer.BadParameter(f"expected LOW-HIGH, such as 1-3, not {text!r}") from error
    if not 0 <= low <= high:
        raise typer.BadParameter("delays must satisfy 0 <= LOW <= HIGH")
    return low, high


@experiment_app.command("drift-capture")
def experiment_drift_capture(
    stack: StackOption,
    store: StoreOption = DEFAULT_STORE,
    failures: Annotated[int, typer.Option(min=1, help="Failures to capture.")] = 12,
    max_episodes: Annotated[int, typer.Option(min=1, help="Stop after this many episodes.")] = 200,
    seed: Annotated[int, typer.Option(help="Seed of the first episode.")] = 0,
    async_delays: Annotated[
        str | None, typer.Option(help="Async inference with arrival delays LOW-HIGH, in steps.")
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue an interrupted capture.")
    ] = False,
) -> None:
    """Capture the drift bench's failures on the reference setup, with native noise."""
    from faultline.experiments.drift import capture_failures
    from faultline.experiments.journal import JournalMismatchError
    from faultline.store.index import CapsuleStore

    loaded = _load_stack(stack)
    try:
        with CapsuleStore(store) as capsule_store:
            ids = capture_failures(
                loaded,
                capsule_store,
                failures=failures,
                max_episodes=max_episodes,
                seed=seed,
                delays=_delays(async_delays),
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except JournalMismatchError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        loaded.close()
    typer.echo(f"captured {len(ids)} failures")
    if len(ids) < failures:
        typer.echo(f"only {len(ids)} of {failures} failures in {max_episodes} episodes", err=True)
        raise typer.Exit(code=1)


@experiment_app.command("drift")
def experiment_drift(
    stack: StackOption,
    condition: Annotated[str, typer.Option(help="Label of the setup this run is on.")],
    store: StoreOption = DEFAULT_STORE,
    attempts: Annotated[
        int, typer.Option(min=0, help="Fresh-noise reruns in arms A and B; 0 skips both arms.")
    ] = 3,
    async_delays: Annotated[
        str | None, typer.Option(help="Use the async capture with delays LOW-HIGH, in steps.")
    ] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Continue an interrupted run.")] = False,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
) -> None:
    """Rerun the captured failures on this setup, for every arm of the drift bench."""
    from faultline.experiments.drift import captured_ids, run_condition
    from faultline.experiments.journal import JournalMismatchError
    from faultline.store.index import CapsuleStore

    loaded = _load_stack(stack)
    try:
        with CapsuleStore(store) as capsule_store:
            report = run_condition(
                loaded,
                capsule_store,
                captured_ids(capsule_store, loaded, _delays(async_delays)),
                condition=condition,
                attempts=attempts,
                delays=_delays(async_delays),
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except JournalMismatchError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        loaded.close()
    text = report.model_dump_json(indent=2)
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    for name in (
        "a_seed",
        "b_seed_and_initial_state",
        "d_closed_loop",
        "e_closed_loop",
        "d_recovered",
        "e_recovered",
    ):
        rate = getattr(report, name)
        typer.echo(f"{name:26} {rate.hits}/{rate.trials}  ({rate.ci95[0]:.2f}-{rate.ci95[1]:.2f})")
    for arm, reproduced, explained, unexplained in (
        ("FaultLine", report.e_closed_loop, report.e_explained, report.e_unexplained),
        ("hand-built", report.d_closed_loop, report.d_explained, report.d_unexplained),
    ):
        typer.echo(
            f"{arm:26} {reproduced.hits} reproduced, {explained} explained, "
            f"{unexplained} unexplained of {reproduced.trials}"
        )
    for field, values in report.setup_changes.items():
        typer.echo(f"changed: {field}: {'; '.join(values)}")


@experiment_app.command("drift-bugs")
def experiment_drift_bugs(
    stack: StackOption,
    store: StoreOption = DEFAULT_STORE,
    bug: Annotated[
        list[str] | None, typer.Option("--bug", help="Only this bug; repeatable.")
    ] = None,
    per_bug: Annotated[int, typer.Option(min=1, help="Failures per bug.")] = 3,
    resume: Annotated[bool, typer.Option("--resume", help="Continue an interrupted run.")] = False,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
) -> None:
    """Plant each known bug and check who names its layer: FaultLine or a plain diff."""
    from faultline.experiments.drift import captured_ids, run_bugs
    from faultline.experiments.journal import JournalMismatchError
    from faultline.store.index import CapsuleStore

    probe = _load_stack(stack)
    probe.close()
    try:
        with CapsuleStore(store) as capsule_store:
            report = run_bugs(
                lambda: _load_stack(stack),
                capsule_store,
                captured_ids(capsule_store, probe),
                stack_name=stack,
                names=bug,
                per_bug=per_bug,
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except JournalMismatchError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    if out:
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(
        f"named by FaultLine {report.e_named}/{report.applicable}, "
        f"by a plain diff {report.d_named}/{report.applicable}"
    )


@experiment_app.command("reproduction")
def experiment_reproduction(
    stack: StackOption,
    store: StoreOption = DEFAULT_STORE,
    clean_episodes: Annotated[
        int, typer.Option(min=1, help="Clean episodes for the reference failure rate.")
    ] = 100,
    discovery_episodes: Annotated[
        int, typer.Option(min=0, help="Episodes with random perturbations.")
    ] = 100,
    attempts: Annotated[int, typer.Option(min=1, help="Reruns per arm per capsule.")] = 10,
    max_capsules: Annotated[int, typer.Option(min=1, help="Capsules evaluated per pool.")] = 20,
    seed: Annotated[int, typer.Option(help="Seed of the first episode.")] = 0,
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue an interrupted run with the same settings.")
    ] = False,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
) -> None:
    """Compare reproduction from capsules with reproduction from seeds."""
    from faultline.experiments.journal import JournalMismatchError
    from faultline.experiments.reproduction import run_reproduction_experiment
    from faultline.store.index import CapsuleStore

    loaded = _load_stack(stack)
    try:
        with CapsuleStore(store) as capsule_store:
            report = run_reproduction_experiment(
                loaded,
                capsule_store,
                clean_episodes=clean_episodes,
                discovery_episodes=discovery_episodes,
                attempts=attempts,
                max_capsules_per_pool=max_capsules,
                seed=seed,
                resume=resume,
                progress=lambda message: typer.echo(message, err=True),
            )
    except JournalMismatchError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    finally:
        loaded.close()
    if out is not None:
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(f"reference failure rate (clean): {report.reference_failure_rate:.3f}")
    for pool in report.pools:
        typer.echo(
            f"\n[{pool.pool}] {pool.failures} failures in {pool.episodes} episodes, {pool.evaluated} evaluated"
        )
        for label, rate in (
            ("action replay exact", pool.action_replay_exact),
            ("capsule (captured noise)", pool.capsule_reproduction),
            ("seed-only", pool.seed_only_reproduction),
            ("capsule (fresh noise)", pool.fresh_noise_reproduction),
        ):
            typer.echo(
                f"  {label:<26} {rate.rate:6.1%}  ({rate.hits}/{rate.trials}, "
                f"95% CI {rate.ci95[0]:.2f}-{rate.ci95[1]:.2f})"
            )
        typer.echo(f"  statistically confirmed    {pool.statistically_confirmed}/{pool.evaluated}")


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
