"""Entry point exposing the toy push stack to FaultLine."""

from __future__ import annotations

from faultline.oracles import NearMissOracle, TaskOutcomeOracle
from faultline.stacks import Stack
from faultline_mujoco.demonstrations import MAX_STEPS, ToyDemonstrations
from faultline_mujoco.env import ToyPushEnv
from faultline_mujoco.policy import ToyVisionPolicy
from faultline_mujoco.scene import INITIAL_STATES


def make_stack() -> Stack:
    return Stack(
        name="mujoco-toy",
        env=ToyPushEnv(),
        policy=ToyVisionPolicy(),
        oracles=[TaskOutcomeOracle(), NearMissOracle(MAX_STEPS)],
        max_steps=MAX_STEPS,
        initial_state_ids=tuple(INITIAL_STATES),
        demonstrations=ToyDemonstrations(),
    )
