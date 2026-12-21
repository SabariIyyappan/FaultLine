"""Find where a replay stops matching the original, in causal order (plan section 4.4).

Within one timestep the causal order is: the observation fed to the policy, the policy's
channels (model input, stochastic input, predicted chunk) in declared order, the executed action,
then the environment's channels after the step (scene state, robot/object state, rendered
observation) in declared order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faultline.schema import ChannelLayer, ChannelSpec, DivergenceCandidate
from faultline.trace import Trace

EXECUTED_ACTION = "executed_action"
STOCHASTIC_INPUT = "stochastic_input"
DEFAULT_ACTION_TOLERANCE = 1e-9


def value_error(a: NDArray[np.float64] | None, b: NDArray[np.float64] | None) -> float:
    """Max absolute difference; infinite if one side is missing or shapes differ."""
    if a is None or b is None:
        return 0.0 if a is None and b is None else math.inf
    if a.shape != b.shape:
        return math.inf
    return float(np.abs(a - b).max()) if a.size else 0.0


def _as_float(value: object) -> NDArray[np.float64] | None:
    return None if value is None else np.asarray(value, dtype=np.float64)


def _observation_error(a: NDArray[Any], b: NDArray[Any] | None) -> float:
    """Like :func:`value_error`, but observations may also hold text such as an instruction."""
    if b is not None and (a.dtype.kind in "US" or b.dtype.kind in "US"):
        return 0.0 if a.tolist() == b.tolist() else math.inf
    return value_error(_as_float(a), _as_float(b))


def locate(
    original: Trace,
    replay: Trace,
    channels: Sequence[ChannelSpec],
    tolerances: Mapping[str, float] | None = None,
    *,
    include_policy: bool = True,
) -> list[DivergenceCandidate]:
    """Every channel's first out-of-tolerance point, ordered causally (earliest first).

    Set ``include_policy=False`` when the replay did not run the policy (action replay).
    """
    tolerances = tolerances or {}
    env_specs = sorted((c for c in channels if c.side == "env"), key=lambda c: c.order)
    policy_specs = sorted((c for c in channels if c.side == "policy"), key=lambda c: c.order)
    env_by_name = {c.name: c for c in env_specs}
    declares_noise = any(c.layer is ChannelLayer.STOCHASTIC_INPUT for c in policy_specs)

    def tolerance(name: str, default: float) -> float:
        return tolerances.get(name, default)

    base_o = original.steps[0].key.step if original.steps else 0
    base_r = replay.steps[0].key.step if replay.steps else 0
    original_inference = {r.key.step - base_o: i for i, r in enumerate(original.inference)}
    replay_inference = {r.key.step - base_r: i for i, r in enumerate(replay.inference)}

    found: list[DivergenceCandidate] = []
    seen: set[str] = set()

    def record(step: int, name: str, layer: ChannelLayer | None, error: float, tol: float) -> None:
        if error > tol and name not in seen:
            seen.add(name)
            found.append(
                DivergenceCandidate(
                    step=step,
                    channel=name,
                    layer=layer,
                    error=error if math.isfinite(error) else 1e300,
                    tolerance=tol,
                )
            )

    for i in range(min(len(original.steps), len(replay.steps))):
        j = original_inference.get(i) if include_policy else None
        if j is not None:
            k = replay_inference.get(i)
            o_chunk = original.inference[j].key.chunk_index
            o_obs = original.observations.get(o_chunk)
            r_obs = (
                replay.observations.get(replay.inference[k].key.chunk_index)
                if k is not None
                else None
            )
            if o_obs is not None:
                for key, value in o_obs.arrays.items():
                    spec = env_by_name.get(key)
                    other = r_obs.arrays.get(key) if r_obs is not None else None
                    record(
                        i,
                        key,
                        ChannelLayer.OBSERVATION,
                        _observation_error(value, other),
                        tolerance(key, spec.default_tolerance if spec else 0.0),
                    )
            if not declares_noise:
                # Every capsule records the noise it used, so compare it even when undeclared.
                r_chunk = replay.inference[k].key.chunk_index if k is not None else None
                record(
                    i,
                    STOCHASTIC_INPUT,
                    ChannelLayer.STOCHASTIC_INPUT,
                    value_error(
                        _as_float(original.stochastic.get(o_chunk)),
                        _as_float(replay.stochastic.get(r_chunk)) if r_chunk is not None else None,
                    ),
                    tolerance(STOCHASTIC_INPUT, 0.0),
                )
            for spec in policy_specs:
                value = original.policy_channel(j, spec.name)
                other = replay.policy_channel(k, spec.name) if k is not None else None
                record(
                    i,
                    spec.name,
                    spec.layer,
                    value_error(value, other),
                    tolerance(spec.name, spec.default_tolerance),
                )

        record(
            i,
            EXECUTED_ACTION,
            ChannelLayer.EXECUTED_ACTION,
            value_error(
                np.asarray(original.steps[i].executed_action, dtype=np.float64),
                np.asarray(replay.steps[i].executed_action, dtype=np.float64),
            ),
            tolerance(EXECUTED_ACTION, DEFAULT_ACTION_TOLERANCE),
        )
        for spec in env_specs:
            record(
                i,
                spec.name,
                spec.layer,
                value_error(original.env_channel(i, spec.name), replay.env_channel(i, spec.name)),
                tolerance(spec.name, spec.default_tolerance),
            )
    return found
