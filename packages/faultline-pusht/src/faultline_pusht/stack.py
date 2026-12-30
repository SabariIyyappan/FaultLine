"""The stack FaultLine loads for `--stack pusht`."""

from __future__ import annotations

from faultline.oracles import TaskOutcomeOracle
from faultline.stacks import Stack
from faultline_pusht import MAX_STEPS
from faultline_pusht.env import PushtEnv
from faultline_pusht.policy import PushtPolicy
from faultline_pusht.repair import PushtDemonstrations, PushtTrainer


def make_stack() -> Stack:
    return Stack(
        name="pusht",
        env=PushtEnv(),
        policy=PushtPolicy(),
        oracles=[TaskOutcomeOracle()],  # what counts as a failure; add your own rules here
        max_steps=MAX_STEPS,
        demonstrations=PushtDemonstrations(),
        repair=PushtTrainer(),
        initial_state_ids=(),  # names of fixed starting scenes, if your benchmark has them
    )
