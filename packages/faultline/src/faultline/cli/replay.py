"""Bring a failure back, and find where it differs."""

from __future__ import annotations

import math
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
    resolve_stack_name,
)

if TYPE_CHECKING:
    pass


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

    with CapsuleStore(store) as capsule_store, explain_refusal():
        capsule = capsule_store.get(ref)
        require_action_replay(capsule)  # before loading a stack, which may be slow
        loaded = installed_stack(resolve_stack_name(capsule.manifest.source.stack, stack))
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
    with CapsuleStore(store) as capsule_store, explain_refusal():
        capsule = capsule_store.get(ref)
        require_policy_rerun(capsule, seed_only=seed_only)
        loaded = installed_stack(resolve_stack_name(capsule.manifest.source.stack, stack))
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

    loaded = installed_stack(stack)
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

    with CapsuleStore(store) as capsule_store, explain_refusal():
        capsule = capsule_store.get(ref)
        if DiagnoseMode(mode) is DiagnoseMode.ACTION_REPLAY:
            require_action_replay(capsule)
        else:
            require_policy_rerun(capsule)
        stack_name = resolve_stack_name(capsule.manifest.source.stack, stack)
        cal = None
        cal_ref: str | None = None
        if calibration == "latest":
            latest = capsule_store.latest_calibration(stack_name)
            if latest is not None:
                cal_ref, cal = latest
        elif calibration != "none":
            cal = capsule_store.get_calibration(calibration)
            cal_ref = calibration
    loaded = installed_stack(stack_name)
    with explain_refusal():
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
