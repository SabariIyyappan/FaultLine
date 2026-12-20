"""The recorder must store exactly what FaultLine's own loop stores (ADR 0008)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from faultline.adapters import EpisodeSpec
from faultline.bench import run_plain_loop
from faultline.capture import CaptureSession, describe_adapters
from faultline.recorder import Recorder
from faultline.replay import action_replay, policy_rerun
from faultline.rollout import rollout
from faultline.schema import InferenceRecord, PerturbationPoint, ReproductionLevel, StepRecord
from faultline.stacks import load_stack
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore

SPEC = EpisodeSpec(
    episode_id="ep",
    seed=4,
    initial_state_id="init-0",
    perturbation_point=PerturbationPoint(values={"light": 0.08, "obs_noise_std": 20.0}),
    max_steps=40,
)


def _untimed(records: list[StepRecord] | list[InferenceRecord]) -> list[object]:
    return [r.model_copy(update={"timestamp": None}) for r in records]


def _only_capsule(root: Path) -> LoadedCapsule:
    with CapsuleStore(root) as store:
        (row,) = store.list()
        return store.get(row.capsule_id)


@pytest.mark.parametrize("ring_chunks", [None, 3])
def test_recorder_and_own_loop_capture_identical_evidence(
    tmp_path: Path, ring_chunks: int | None
) -> None:
    stack = load_stack("mujoco-toy")
    with CapsuleStore(tmp_path / "own") as store:
        session = CaptureSession(
            describe_adapters(stack.env, stack.policy),
            stack.oracles,
            store=store,
            stack_name=stack.name,
            ring_chunks=ring_chunks,
        )
        rollout(stack.env, stack.policy, SPEC, session, eval_id="same")
    recorder = Recorder.for_stack(
        stack, tmp_path / "recorded", eval_id="same", ring_chunks=ring_chunks, strict=True
    )
    run_plain_loop(stack, SPEC, recorder)

    own, recorded = _only_capsule(tmp_path / "own"), _only_capsule(tmp_path / "recorded")
    assert _untimed(own.steps()) == _untimed(recorded.steps())
    assert _untimed(own.inference()) == _untimed(recorded.inference())
    assert own.array_groups() == recorded.array_groups()
    for group in own.array_groups():
        a, b = own.arrays(group), recorded.arrays(group)
        assert a.keys() == b.keys()
        for name in a:
            assert a[name].dtype == b[name].dtype
            assert np.array_equal(a[name], b[name])

    same = {"captured_at": "", "artifacts": (), "source": own.manifest.source}
    assert own.manifest.model_copy(update=same) == recorded.manifest.model_copy(update=same)

    exact = ReproductionLevel.EXACT_EXECUTION_REPLAY
    assert action_replay(stack.env, stack.policy, recorded).result.level is exact
    assert policy_rerun(stack.env, stack.policy, recorded).result.level is exact
    stack.close()
