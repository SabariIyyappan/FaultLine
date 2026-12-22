"""The stack FaultLine loads for `--stack maniskill-pushcube`."""

from __future__ import annotations

from faultline.oracles import TaskOutcomeOracle
from faultline.stacks import Stack
from faultline_maniskill import MAX_STEPS
from faultline_maniskill.env import ManiskillEnv
from faultline_maniskill.policy import PpoPolicy


def make_stack() -> Stack:
    return Stack(
        name="maniskill-pushcube",
        env=ManiskillEnv(),
        policy=PpoPolicy(),
        oracles=[TaskOutcomeOracle()],
        max_steps=MAX_STEPS,
        initial_state_ids=(),
    )
