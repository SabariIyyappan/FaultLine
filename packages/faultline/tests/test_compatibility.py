"""Capsules written by released versions must keep loading, with the same ID, and replaying."""

from __future__ import annotations

from pathlib import Path

import pytest

from faultline.ids import content_id
from faultline.replay import action_replay, policy_rerun
from faultline.schema import ReproductionLevel
from faultline.store.capsule import LoadedCapsule, read_capsule

from .fakes import FakeEnv, FakePolicy

RELEASED = sorted((Path(__file__).parent / "data").glob("v*/*"))


@pytest.fixture(params=RELEASED, ids=lambda p: p.parent.name)
def capsule(request: pytest.FixtureRequest) -> LoadedCapsule:
    return read_capsule(request.param)


def test_released_capsules_are_covered() -> None:
    assert RELEASED


def test_released_capsule_keeps_its_id(capsule: LoadedCapsule) -> None:
    assert capsule.capsule_id == capsule.path.name
    assert content_id(capsule.manifest) == capsule.path.name


def test_released_capsule_still_replays(capsule: LoadedCapsule) -> None:
    exact = ReproductionLevel.EXACT_EXECUTION_REPLAY
    assert action_replay(FakeEnv(), FakePolicy(), capsule).result.level is exact
    assert policy_rerun(FakeEnv(), FakePolicy(), capsule).result.level is exact
