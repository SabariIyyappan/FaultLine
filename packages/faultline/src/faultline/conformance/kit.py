"""Adapter conformance kit (plan section 12.6).

Declared capabilities are verified, not trusted. Each check exercises one promise an adapter makes
and the kit reports the *measured* capability set: a declared capability whose check fails is
dropped. FaultLine never upgrades a capability an adapter did not declare.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from faultline import __version__
from faultline.adapters import (
    Array,
    EnvAdapter,
    EpisodeContext,
    EpisodeSpec,
    FailureOracle,
    InferenceOutput,
    Observation,
    PolicyAdapter,
    Snapshot,
    StepOutput,
)
from faultline.divergence.locate import value_error
from faultline.ids import content_id
from faultline.replay.reset_check import compare_after_use, describe
from faultline.schema import (
    Calibration,
    Capabilities,
    ChannelLayer,
    CheckResult,
    CheckStatus,
    ConformanceReport,
    ConstructionRecipe,
    EnvCapabilities,
    JoinKey,
    PolicyCapabilities,
    ReproductionLevel,
    ResetStatus,
)

DEFAULT_SEED = 7


class _InterruptedError(Exception):
    """Raised by the kit's observer to abort an episode part-way."""


@dataclass
class _Run:
    initial: Observation
    actions: list[Array] = field(default_factory=list[Array])
    outputs: list[StepOutput] = field(default_factory=list[StepOutput])

    @property
    def draws(self) -> list[Array | None]:
        return [o.perturbation_draws for o in self.outputs]


@dataclass
class _Context:
    env: EnvAdapter
    policy: PolicyAdapter
    recipe: ConstructionRecipe
    seed: int
    initial_state_id: str | None
    steps: int
    tolerances: Mapping[str, float]

    def tolerance(self, name: str) -> float:
        return self.tolerances.get(name, 0.0)


# ---------------------------------------------------------------------------- contract
class AdapterContractError(TypeError):
    """An adapter lacks a method or returns the wrong type, so it cannot be checked yet."""


def _require_methods(adapter: object, protocol: type, role: str) -> None:
    expected = [name for name in vars(protocol) if not name.startswith("_")]
    missing = [name for name in expected if not callable(getattr(adapter, name, None))]
    if missing:
        raise AdapterContractError(
            f"{role} {type(adapter).__name__} is missing: {', '.join(missing)}"
        )


def _require_type(adapter: object, method: str, value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise AdapterContractError(
            f"{type(adapter).__name__}.{method}() returned {type(value).__name__}, "
            f"expected faultline.adapters.{expected.__name__}"
        )


def validate_contract(
    env: EnvAdapter, policy: PolicyAdapter, seed: int, initial_state_id: str | None
) -> None:
    """Catch wrong shapes of an adapter early, with a message that names the method."""
    _require_methods(env, EnvAdapter, "environment adapter")
    _require_methods(policy, PolicyAdapter, "policy adapter")
    env.build(env.recipe(None))
    policy.reset()
    observation = env.reset(seed, initial_state_id)
    _require_type(env, "reset", observation, Observation)
    noise = policy.sample_stochastic_input(np.random.default_rng(0))
    output = policy.infer(observation, noise)
    _require_type(policy, "infer", output, InferenceOutput)
    shape = np.asarray(output.action_chunk).shape
    if len(shape) != 2:
        raise AdapterContractError(
            f"{type(policy).__name__}.infer() returned an action chunk with shape "
            f"{shape}, expected (chunk_size, action_dim)"
        )
    result = env.step(np.asarray(output.action_chunk[0], dtype=np.float64))
    _require_type(env, "step", result, StepOutput)
    _require_type(env, "step().observation", result.observation, Observation)


# ---------------------------------------------------------------------------- driving helpers
def _drive(
    ctx: _Context,
    steps: int,
    *,
    actions: Sequence[Array] | None = None,
    draws: Sequence[Array | None] | None = None,
    snapshot: Snapshot | None = None,
    start: Observation | None = None,
    rebuild: bool = True,
    reset: bool = True,
    noise_seed: int = 0,
) -> _Run:
    """Step the environment, taking actions from ``actions`` or from the policy.

    ``start`` continues the current episode in place, from the observation it last returned.
    """
    env, policy = ctx.env, ctx.policy
    if rebuild:
        env.build(ctx.recipe)
    observation = start
    if reset:
        policy.reset()
        observation = env.reset(ctx.seed, ctx.initial_state_id)
    if snapshot is not None:
        observation = env.restore(snapshot)
    if observation is None:
        raise ValueError("nothing to start from: pass reset=True, a snapshot, or start")
    run = _Run(initial=observation)
    chunk = policy.identity().action_chunk
    per_chunk = chunk.n_action_steps if chunk else 1
    rng = np.random.default_rng([noise_seed, 3])
    queue: list[Array] = []
    for i in range(steps):
        if actions is not None:
            if i >= len(actions):
                break
            action = np.asarray(actions[i], dtype=np.float64)
        else:
            if not queue:
                output = policy.infer(observation, policy.sample_stochastic_input(rng))
                queue = [np.asarray(a, dtype=np.float64) for a in output.action_chunk[:per_chunk]]
            action = queue.pop(0)
        draw = draws[i] if draws is not None and i < len(draws) else None
        step_output = env.step(action, draw)
        run.actions.append(action)
        run.outputs.append(step_output)
        observation = step_output.observation
        if step_output.done:
            break
    return run


def _observation_error(ctx: _Context, a: Observation, b: Observation) -> tuple[str, float] | None:
    for key in sorted(set(a.arrays) | set(b.arrays)):
        left, right = a.arrays.get(key), b.arrays.get(key)
        error = value_error(
            None if left is None else np.asarray(left, dtype=np.float64),
            None if right is None else np.asarray(right, dtype=np.float64),
        )
        if error > ctx.tolerance(key):
            return key, error
    return None


def _first_mismatch(ctx: _Context, a: _Run, b: _Run) -> str | None:
    """Describe the first difference between two runs, or ``None`` if they agree."""
    if len(a.outputs) != len(b.outputs):
        return f"episode length differs: {len(a.outputs)} vs {len(b.outputs)} steps"
    for i, (left, right) in enumerate(zip(a.outputs, b.outputs, strict=True)):
        for name in sorted(set(left.channels) | set(right.channels)):
            lv, rv = left.channels.get(name), right.channels.get(name)
            error = value_error(
                None if lv is None else np.asarray(lv, dtype=np.float64),
                None if rv is None else np.asarray(rv, dtype=np.float64),
            )
            if error > ctx.tolerance(name):
                return f"channel {name!r} differs at step {i} (error {error:.3g})"
        observed = _observation_error(ctx, left.observation, right.observation)
        if observed is not None:
            return f"observation {observed[0]!r} differs at step {i} (error {observed[1]:.3g})"
        if (left.done, left.success) != (right.done, right.success):
            return f"termination differs at step {i}"
    return None


# ---------------------------------------------------------------------------- checks
def _ok(name: str, detail: str, measures: tuple[str, ...] = ()) -> CheckResult:
    return CheckResult(name=name, status=CheckStatus.PASS, detail=detail, measures=measures)


def _fail(name: str, detail: str, measures: tuple[str, ...] = ()) -> CheckResult:
    return CheckResult(name=name, status=CheckStatus.FAIL, detail=detail, measures=measures)


def _skip(name: str, detail: str, measures: tuple[str, ...] = ()) -> CheckResult:
    return CheckResult(name=name, status=CheckStatus.SKIP, detail=detail, measures=measures)


def check_identity(ctx: _Context, isolated: Callable[[], Mapping[str, str]] | None) -> CheckResult:
    name = "identity_stable"
    ctx.env.build(ctx.recipe)
    ctx.env.reset(ctx.seed, ctx.initial_state_id)
    first = _fingerprint(ctx.env, ctx.policy, ctx.recipe)
    second = _fingerprint(ctx.env, ctx.policy, ctx.recipe)
    if first != second:
        changed = ", ".join(k for k in first if first[k] != second.get(k))
        return _fail(name, f"identity changes between calls: {changed}")
    if isolated is None:
        return _ok(name, "stable across repeated calls (cross-process check needs a stack name)")
    try:
        other = isolated()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        return _fail(name, f"could not compute identity in a fresh process: {error}")
    if other != first:
        changed = ", ".join(k for k in first if first[k] != other.get(k))
        return _fail(name, f"identity differs in a fresh process: {changed}")
    return _ok(name, "stable across repeated calls and a fresh process")


def check_recipe(ctx: _Context) -> CheckResult:
    name = "recipe_deterministic"
    measures = ("env.build_time_perturbations",)
    space = ctx.env.perturbation_space()
    if content_id(ctx.env.recipe(None)) != content_id(ctx.env.recipe(None)):
        return _fail(name, "the nominal recipe changes between calls", measures)
    if space is None:
        return _ok(name, "nominal recipe is deterministic; no perturbation space declared")
    from faultline.campaign import sample_points

    for point in sample_points(space, 3, np.random.default_rng(0)):
        recipe = ctx.env.recipe(point)
        if content_id(recipe) != content_id(ctx.env.recipe(point)):
            return _fail(name, f"recipe for {dict(point.values)} changes between calls", measures)
        if content_id(recipe) == content_id(ctx.env.recipe(None)):
            return _fail(
                name, f"perturbation {dict(point.values)} does not change the recipe", measures
            )
        ctx.env.build(recipe)
    ctx.env.build(ctx.recipe)
    return _ok(name, "recipes are deterministic and perturbations change them", measures)


def check_reset(ctx: _Context) -> CheckResult:
    name = "reset_repeatable"
    measures = ("env.restageable_initial_condition",)
    first = _drive(ctx, 0)
    second = _drive(ctx, 0)
    mismatch = _observation_error(ctx, first.initial, second.initial)
    if mismatch is not None:
        return _fail(
            name,
            f"same seed and initial state give a different observation {mismatch[0]!r} "
            f"(error {mismatch[1]:.3g})",
            measures,
        )
    return _ok(name, "same seed and initial state give the same initial observation", measures)


def check_reset_after_use(ctx: _Context, reference: _Run) -> CheckResult:
    """A reset must give the same start whether or not an episode ran before it (ADR 0011)."""
    name = "reset_after_use"
    measures = ("env.restageable_initial_condition",)
    result, _ = compare_after_use(
        ctx.env,
        ctx.recipe,
        seed=ctx.seed,
        initial_state_id=ctx.initial_state_id,
        actions=reference.actions,
        draws=reference.draws,
    )
    if result.status is ResetStatus.DIFFERENT:
        return _fail(
            name,
            f"a reset after {len(reference.actions)} steps differs from one on a new scene: "
            f"{describe(result.differences)}",
            measures,
        )
    return _ok(name, "a reset gives the same start on a new scene and after an episode", measures)


def check_determinism(ctx: _Context) -> tuple[CheckResult, _Run]:
    name = "physics_deterministic"
    measures = ("env.deterministic_physics", "env.step_perturbations")
    reference = _drive(ctx, ctx.steps)
    again = _drive(ctx, ctx.steps, actions=reference.actions, draws=reference.draws)
    mismatch = _first_mismatch(ctx, reference, again)
    if mismatch:
        return _fail(
            name, f"same state, actions, and draws diverge: {mismatch}", measures
        ), reference
    detail = f"{len(reference.outputs)} steps reproduce exactly from the same actions and draws"
    return _ok(name, detail, measures), reference


def check_snapshot(ctx: _Context, reference: _Run) -> CheckResult:
    name = "snapshot_restore"
    measures = ("env.snapshot_restore",)
    if not ctx.env.capabilities().snapshot_restore:
        return _skip(name, "not declared", measures)
    # Halfway through the reference episode, which may be shorter than the step budget.
    half = max(len(reference.outputs) // 2, 1)
    rest, rest_draws = reference.actions[half:], reference.draws[half:]
    lead = _drive(ctx, half, actions=reference.actions, draws=reference.draws)
    if not rest or (lead.outputs and lead.outputs[-1].done):
        return _skip(name, "episode ended before the snapshot point; increase --steps", measures)
    snapshot = ctx.env.snapshot()
    # The run that was never interrupted is the truth. Comparing restored runs only with each other
    # would accept a restore that is wrong in the same way every time.
    uninterrupted = _drive(
        ctx,
        len(rest),
        actions=rest,
        draws=rest_draws,
        start=lead.outputs[-1].observation,
        rebuild=False,
        reset=False,
    )
    for rebuild, where in ((False, "on the same instance"), (True, "into a rebuilt scene")):
        restored = _drive(
            ctx,
            len(rest),
            actions=rest,
            draws=rest_draws,
            snapshot=snapshot,
            rebuild=rebuild,
            reset=rebuild,
        )
        mismatch = _first_mismatch(ctx, uninterrupted, restored)
        if mismatch:
            return _fail(
                name, f"restore {where} differs from the uninterrupted run: {mismatch}", measures
            )
        initial = _observation_error(ctx, uninterrupted.initial, restored.initial)
        if initial is not None:
            return _fail(
                name,
                f"restore {where} returns a different observation {initial[0]!r} "
                f"(error {initial[1]:.3g})",
                measures,
            )
    return _ok(
        name,
        f"restoring at step {half} continues like the uninterrupted run, in place and after a "
        "rebuild",
        measures,
    )


def check_coverage(ctx: _Context, reference: _Run) -> CheckResult:
    """Warn when the probe episode left part of the scene untouched."""
    name = "probe_moves_scene"
    layers = (ChannelLayer.SCENE_STATE, ChannelLayer.ROBOT_OBJECT_STATE)
    still = [
        spec.name
        for spec in ctx.env.channels()
        if spec.layer in layers
        and all(
            value_error(
                np.asarray(o.channels.get(spec.name, 0.0), float),
                np.asarray(reference.outputs[0].channels.get(spec.name, 0.0), float),
            )
            == 0.0
            for o in reference.outputs
        )
    ]
    if still:
        return CheckResult(
            name=name,
            status=CheckStatus.WARN,
            detail=(
                f"{', '.join(still)} never changed in {len(reference.outputs)} steps, so the checks "
                "above did not test contact with it; increase --steps"
            ),
        )
    return _ok(name, "every state channel changed during the probe episode")


def check_inference(ctx: _Context) -> list[CheckResult]:
    policy = ctx.policy
    determinism = "inference_deterministic"
    control = "stochastic_input_control"
    ctx.env.build(ctx.recipe)
    observation = ctx.env.reset(ctx.seed, ctx.initial_state_id)
    noise = policy.sample_stochastic_input(np.random.default_rng([0, 11]))

    def infer(stochastic: Array | None) -> InferenceOutput:
        policy.reset()
        return policy.infer(observation, stochastic)

    first, second = infer(noise), infer(noise)
    results: list[CheckResult] = []
    differs = _output_difference(ctx, first, second)
    if differs:
        results.append(
            _fail(determinism, f"same input gives {differs}", ("policy.deterministic_inference",))
        )
    else:
        results.append(
            _ok(
                determinism,
                "same observation and stochastic input give the same output",
                ("policy.deterministic_inference",),
            )
        )

    measures = ("policy.stochastic_input_control",)
    if noise is None:
        results.append(_ok(control, "policy is deterministic (no stochastic input)", measures))
        return results
    echoed = first.stochastic_input
    if echoed is None or value_error(np.asarray(echoed, float), np.asarray(noise, float)) > 0:
        results.append(
            _fail(control, "output does not report the supplied stochastic input", measures)
        )
        return results
    other = policy.sample_stochastic_input(np.random.default_rng([1, 11]))
    if other is None:
        results.append(_fail(control, "stochastic input is sometimes None", measures))
        return results
    changed = infer(other)
    if (
        value_error(np.asarray(changed.action_chunk, float), np.asarray(first.action_chunk, float))
        == 0.0
    ):
        results.append(
            _fail(control, "a different stochastic input does not change the actions", measures)
        )
        return results
    results.append(_ok(control, "supplied stochastic input is used verbatim and matters", measures))
    return results


def _output_difference(ctx: _Context, a: InferenceOutput, b: InferenceOutput) -> str | None:
    error = value_error(np.asarray(a.action_chunk, float), np.asarray(b.action_chunk, float))
    if error > ctx.tolerance("predicted_chunk"):
        return f"different actions (error {error:.3g})"
    for name in sorted(set(a.channels) | set(b.channels)):
        lv, rv = a.channels.get(name), b.channels.get(name)
        error = value_error(
            None if lv is None else np.asarray(lv, float),
            None if rv is None else np.asarray(rv, float),
        )
        if error > ctx.tolerance(name):
            return f"different channel {name!r} (error {error:.3g})"
    return None


def check_channels(ctx: _Context, reference: _Run) -> list[CheckResult]:
    env_specs = list(ctx.env.channels())
    policy_specs = list(ctx.policy.channels())
    results: list[CheckResult] = []
    names = [c.name for c in env_specs + policy_specs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        results.append(_fail("channels_declared", f"duplicate channel names: {duplicates}"))
        return results
    missing_env = sorted(
        {c.name for c in env_specs for o in reference.outputs if c.name not in o.channels}
    )
    ctx.env.build(ctx.recipe)
    observation = ctx.env.reset(ctx.seed, ctx.initial_state_id)
    ctx.policy.reset()
    output = ctx.policy.infer(
        observation, ctx.policy.sample_stochastic_input(np.random.default_rng(0))
    )
    implicit = {"stochastic_input", "predicted_chunk"}
    missing_policy = sorted(
        c.name for c in policy_specs if c.name not in output.channels and c.name not in implicit
    )
    if missing_env or missing_policy:
        results.append(
            _fail(
                "channels_declared",
                f"declared but not emitted: env {missing_env or '-'}, policy {missing_policy or '-'}",
            )
        )
    else:
        unlayered = sorted(c.name for c in env_specs + policy_specs if c.layer is None)
        detail = f"{len(names)} channels emitted as declared"
        if unlayered:
            detail += f"; without a causal layer (cannot be substituted): {unlayered}"
        results.append(_ok("channels_declared", detail))

    measures = ("policy.exposes_model_input",)
    exposes = any(
        c.layer is ChannelLayer.MODEL_INPUT and c.name in output.channels for c in policy_specs
    )
    results.append(
        _ok("model_input_exposed", "a model-input channel is emitted", measures)
        if exposes
        else _fail("model_input_exposed", "no emitted channel has layer model_input", measures)
    )

    chunk = ctx.policy.identity().action_chunk
    actions = np.asarray(output.action_chunk, dtype=np.float64)
    problems: list[str] = []
    if actions.ndim != 2:
        problems.append(f"action chunk has shape {actions.shape}, expected (chunk_size, dim)")
    elif chunk is not None and actions.shape[0] != chunk.chunk_size:
        problems.append(f"chunk has {actions.shape[0]} actions, identity says {chunk.chunk_size}")
    if not bool(np.isfinite(actions).all()):
        problems.append("action chunk contains non-finite values")
    results.append(
        _fail("action_chunk_shape", "; ".join(problems))
        if problems
        else _ok("action_chunk_shape", f"chunks have shape {actions.shape}")
    )
    return results


class _OrderingObserver:
    """Validates the lifecycle callback stream and can abort an episode part-way."""

    def __init__(self, interrupt_at: int | None = None) -> None:
        self.interrupt_at = interrupt_at
        self.errors: list[str] = []
        self.started = False
        self.last_seq = -1
        self.next_step = 0
        self.last_chunk = -1
        self.ended = False

    def on_episode_start(self, context: EpisodeContext) -> None:
        if self.started:
            self.errors.append("episode started twice")
        self.started = True

    def _sequence(self, key: JoinKey) -> None:
        if not self.started or self.ended:
            self.errors.append(f"event outside an episode at seq {key.seq}")
        if key.seq <= self.last_seq:
            self.errors.append(f"seq {key.seq} after {self.last_seq}")
        if key.chunk_index < self.last_chunk:
            self.errors.append(f"chunk {key.chunk_index} after {self.last_chunk}")
        self.last_seq, self.last_chunk = key.seq, key.chunk_index

    def on_inference(self, key: JoinKey, observation: Observation, output: InferenceOutput) -> None:
        self._sequence(key)
        if key.step != self.next_step:
            self.errors.append(f"inference at step {key.step}, expected {self.next_step}")

    def on_step(self, key: JoinKey, action: Array, output: StepOutput) -> None:
        self._sequence(key)
        if key.step != self.next_step:
            self.errors.append(f"step {key.step}, expected {self.next_step}")
        self.next_step += 1
        if self.interrupt_at is not None and key.step >= self.interrupt_at:
            raise _InterruptedError

    def on_episode_end(self, episode_id: str, success: bool, termination_reason: str) -> None:
        if not self.started:
            self.errors.append("episode ended before it started")
        self.ended = True


def check_lifecycle(ctx: _Context, *, deterministic: bool) -> CheckResult:
    """Callback order, and that an interrupted episode leaves no state behind."""
    from faultline.rollout import RolloutControl, rollout
    from faultline.trace import TraceRecorder

    name = "lifecycle_and_resume"
    spec = EpisodeSpec(
        episode_id="conformance",
        seed=ctx.seed,
        initial_state_id=ctx.initial_state_id,
        max_steps=ctx.steps,
    )
    control = RolloutControl(recipe=ctx.recipe)
    observer = _OrderingObserver()
    rollout(ctx.env, ctx.policy, spec, observer, eval_id="conformance", control=control)
    if observer.errors or not observer.ended:
        return _fail(name, f"callback order: {observer.errors[:3] or ['episode never ended']}")

    if not deterministic:
        return _ok(
            name,
            "callbacks arrive in order (state leaks after interruption need determinism to check)",
        )
    clean = TraceRecorder()
    rollout(ctx.env, ctx.policy, spec, clean, eval_id="conformance", control=control)
    interrupted = _OrderingObserver(interrupt_at=max(ctx.steps // 3, 1))
    with contextlib.suppress(_InterruptedError):
        rollout(ctx.env, ctx.policy, spec, interrupted, eval_id="conformance", control=control)
    resumed = TraceRecorder()
    rollout(ctx.env, ctx.policy, spec, resumed, eval_id="conformance", control=control)
    a, b = clean.trace, resumed.trace
    if len(a.steps) != len(b.steps):
        return _fail(name, "episode after an interruption has a different length")
    for i, (left, right) in enumerate(zip(a.steps, b.steps, strict=True)):
        if left.executed_action != right.executed_action:
            return _fail(name, f"episode after an interruption differs at step {i}: state leaked")
    return _ok(name, "callbacks arrive in order; an interrupted episode leaves no state behind")


def check_records(
    ctx: _Context, oracles: Sequence[FailureOracle], capabilities: Capabilities
) -> CheckResult:
    """Capture a capsule, read it back with full verification, and action-replay it."""
    from faultline.capture import CaptureSession, describe_adapters
    from faultline.replay import UnsupportedReplayError, action_replay, classify
    from faultline.rollout import RolloutControl, rollout
    from faultline.store.capsule import InvalidNameError, read_capsule
    from faultline.store.index import CapsuleStore

    name = "records_valid"
    spec = EpisodeSpec(
        episode_id="conformance",
        seed=ctx.seed,
        initial_state_id=ctx.initial_state_id,
        max_steps=ctx.steps,
    )
    with (
        tempfile.TemporaryDirectory(prefix="faultline-conformance-") as tmp,
        CapsuleStore(Path(tmp)) as store,
    ):
        session = CaptureSession(
            describe_adapters(ctx.env, ctx.policy, capabilities),
            oracles,
            store=store,
            persist_all=True,
        )
        try:
            result = rollout(
                ctx.env,
                ctx.policy,
                spec,
                session,
                eval_id="conformance",
                control=RolloutControl(recipe=ctx.recipe),
            )
        except InvalidNameError as error:
            return _fail(name, str(error))
        capsule = session.results[0].capsule
        if capsule is None:
            return _fail(name, "capture produced no capsule")
        loaded = read_capsule(capsule.path)
        if len(loaded.steps()) != result.steps:
            return _fail(name, "capsule step count does not match the rollout")
        if not capabilities.env.snapshot_restore:
            return _ok(name, "records join, validate, and round-trip")
        try:
            outcome = action_replay(ctx.env, ctx.policy, loaded, oracles=oracles)
        except UnsupportedReplayError as error:
            return _fail(name, f"action replay refused: {error}")
        level = outcome.result.level.value
        if not outcome.comparison.outcome_match:
            return _fail(name, f"action replay of a fresh capsule changed the outcome ({level})")
        # The result's own level may be capped by the policy; the simulator must still repeat.
        replayed = classify(outcome.comparison)
        if (
            capabilities.env.deterministic_physics
            and replayed is not ReproductionLevel.EXACT_EXECUTION_REPLAY
        ):
            return _fail(
                name,
                f"restore and deterministic physics are claimed, but replaying a fresh capsule "
                f"was not exact ({replayed.value})",
            )
    return _ok(name, f"records join, validate, and round-trip; action replay: {level}")


# ---------------------------------------------------------------------------- report
def _fingerprint(
    env: EnvAdapter, policy: PolicyAdapter, recipe: ConstructionRecipe
) -> dict[str, str]:
    return {
        "env": content_id(env.identity()),
        "policy": content_id(policy.identity()),
        "recipe": content_id(recipe),
        "env_capabilities": content_id(env.capabilities()),
        "policy_capabilities": content_id(policy.capabilities()),
    }


def stack_fingerprint(stack_name: str, seed: int = DEFAULT_SEED) -> dict[str, str]:
    """Identity fingerprint of a freshly loaded stack (run in a separate process by the kit)."""
    from faultline.stacks import load_stack

    stack = load_stack(stack_name)
    try:
        recipe = stack.env.recipe(None)
        stack.env.build(recipe)
        stack.env.reset(seed, stack.initial_state_ids[0] if stack.initial_state_ids else None)
        return _fingerprint(stack.env, stack.policy, recipe)
    finally:
        stack.close()


def _isolated_fingerprint(stack_name: str, seed: int) -> Callable[[], dict[str, str]]:
    def run() -> dict[str, str]:
        code = (
            "import json, sys; from faultline.conformance.kit import stack_fingerprint; "
            "print(json.dumps(stack_fingerprint(sys.argv[1], int(sys.argv[2]))))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code, stack_name, str(seed)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip().splitlines()[-1:] or "failed")
        # Simulators may print to stdout, even after FaultLine's line (Vulkan at shutdown, say).
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        if not lines:
            raise ValueError(f"no result printed; stdout ended with {completed.stdout[-200:]!r}")
        result: dict[str, str] = json.loads(lines[-1])
        return result

    return run


def _declared_flags(declared: Capabilities) -> set[str]:
    return {
        f"{side}.{name}"
        for side, values in (
            ("env", declared.env.model_dump()),
            ("policy", declared.policy.model_dump()),
        )
        for name, value in values.items()
        if value is True
    }


def _soften_undeclared(declared: Capabilities, checks: Sequence[CheckResult]) -> list[CheckResult]:
    """A failing check only matters if it measures something the adapter claims."""
    flags = _declared_flags(declared)
    softened: list[CheckResult] = []
    for check in checks:
        if check.status is CheckStatus.FAIL and check.measures and not flags & set(check.measures):
            check = check.model_copy(
                update={"status": CheckStatus.WARN, "detail": f"{check.detail} (not declared)"}
            )
        softened.append(check)
    return softened


def _measured(declared: Capabilities, checks: Sequence[CheckResult]) -> Capabilities:
    failed = {m for c in checks if c.status is not CheckStatus.PASS for m in c.measures}

    def keep(prefix: str, name: str, value: bool) -> bool:
        return value and f"{prefix}.{name}" not in failed

    env = declared.env.model_dump()
    policy = declared.policy.model_dump()
    return Capabilities(
        env=EnvCapabilities(**{k: keep("env", k, bool(v)) for k, v in env.items()}),
        policy=PolicyCapabilities(**{k: keep("policy", k, bool(v)) for k, v in policy.items()}),
        measured=True,
    )


def _claims(declared: Capabilities, measured: Capabilities) -> CheckResult:
    dropped = [
        f"{side}.{k}"
        for side, d, m in (
            ("env", declared.env.model_dump(), measured.env.model_dump()),
            ("policy", declared.policy.model_dump(), measured.policy.model_dump()),
        )
        for k in d
        if d[k] and not m[k]
    ]
    if dropped:
        return _fail("capabilities_verified", f"declared but not measured: {', '.join(dropped)}")
    return _ok("capabilities_verified", "every declared capability was measured")


def check_adapters(
    env: EnvAdapter,
    policy: PolicyAdapter,
    *,
    oracles: Sequence[FailureOracle] = (),
    stack_name: str | None = None,
    seed: int = DEFAULT_SEED,
    initial_state_id: str | None = None,
    steps: int = 24,
    calibration: Calibration | None = None,
    isolated_identity: bool = True,
) -> ConformanceReport:
    """Run every conformance check against an environment and policy pair."""
    from faultline.oracles import TaskOutcomeOracle

    validate_contract(env, policy, seed, initial_state_id)
    declared = Capabilities(env=env.capabilities(), policy=policy.capabilities())
    tolerances: dict[str, float] = {
        c.name: c.default_tolerance for c in [*env.channels(), *policy.channels()]
    }
    if calibration is not None:
        tolerances.update(calibration.tolerances())
    ctx = _Context(
        env=env,
        policy=policy,
        recipe=env.recipe(None),
        seed=seed,
        initial_state_id=initial_state_id,
        steps=steps,
        tolerances=tolerances,
    )
    isolated = _isolated_fingerprint(stack_name, seed) if stack_name and isolated_identity else None
    checks: list[CheckResult] = [check_identity(ctx, isolated), check_recipe(ctx), check_reset(ctx)]
    determinism, reference = check_determinism(ctx)
    checks.append(determinism)
    checks.append(check_reset_after_use(ctx, reference))
    if env.capabilities().step_perturbations and all(d is None for d in reference.draws):
        checks.append(
            _fail(
                "step_draws_reported",
                "step perturbations declared but no step reports its draws",
                ("env.step_perturbations",),
            )
        )
    checks.append(check_snapshot(ctx, reference))
    checks.append(check_coverage(ctx, reference))
    checks.extend(check_inference(ctx))
    checks.extend(check_channels(ctx, reference))
    # Comparing episodes exactly is only fair if both the physics and the policy repeat exactly.
    repeatable = determinism.status is CheckStatus.PASS and (
        declared.policy.deterministic_inference
    )
    checks.append(check_lifecycle(ctx, deterministic=repeatable))
    measured = _measured(declared, checks)
    checks.append(check_records(ctx, list(oracles) or [TaskOutcomeOracle()], measured))
    checks = _soften_undeclared(declared, checks)
    measured = _measured(declared, checks)
    checks.append(_claims(declared, measured))

    ctx.env.build(ctx.recipe)
    ctx.env.reset(seed, initial_state_id)
    return ConformanceReport(
        faultline_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stack=stack_name,
        env_identity=env.identity(),
        policy_identity=policy.identity(),
        declared=declared,
        measured=measured,
        checks=tuple(checks),
    )


def report_applies(report: ConformanceReport, env: EnvAdapter, policy: PolicyAdapter) -> bool:
    """True if ``report`` was produced for these exact adapter versions."""

    episode_fields = {"env_seed": None, "initial_state_id": None}
    current_env = env.identity().model_copy(update=episode_fields)
    reported_env = report.env_identity.model_copy(update=episode_fields)
    return content_id(current_env) == content_id(reported_env) and content_id(
        policy.identity()
    ) == content_id(report.policy_identity)
