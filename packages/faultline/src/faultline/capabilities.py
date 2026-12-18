"""Map capabilities to the strongest reproduction level FaultLine may claim (plan section 12.4)."""

from __future__ import annotations

from faultline.schema import Capabilities, ReproductionLevel


def max_reproduction_level(caps: Capabilities) -> ReproductionLevel:
    """Strongest level any attempt on a capsule with ``caps`` can honestly reach."""
    env, policy = caps.env, caps.policy
    if env.snapshot_restore:
        exact = (
            env.deterministic_physics
            and policy.stochastic_input_control
            and policy.deterministic_inference
        )
        if exact:
            return ReproductionLevel.EXACT_EXECUTION_REPLAY
        return ReproductionLevel.TRAJECTORY_REPLAY
    if env.restageable_initial_condition:
        return ReproductionLevel.STATISTICAL_REPRODUCTION
    return ReproductionLevel.NOT_REPRODUCED


def supports_action_replay(caps: Capabilities) -> bool:
    """Action replay needs the scene to be restored exactly."""
    return caps.env.snapshot_restore


def supports_policy_rerun(caps: Capabilities) -> bool:
    """Policy rerun needs the initial condition to be re-created, by restore or re-staging."""
    return caps.env.snapshot_restore or caps.env.restageable_initial_condition


def cap_level(level: ReproductionLevel, caps: Capabilities) -> ReproductionLevel:
    """Clamp an observed level so it never exceeds what ``caps`` allow."""
    return level.weaker_of(max_reproduction_level(caps))
