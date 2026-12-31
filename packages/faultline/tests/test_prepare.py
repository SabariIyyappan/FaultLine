from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from faultline.adapters import DemoCopy
from faultline.cli import app, repair
from faultline.ids import content_id
from faultline.repair.prepare import PrepareError, changed_copies, choose_copies, prepare_data
from faultline.schema import (
    AxisKind,
    AxisRange,
    EnvIdentity,
    PerturbationAxis,
    PerturbationPoint,
    PerturbationSpace,
    PolicyIdentity,
    RepairLineage,
    RepairPlan,
    RepairTarget,
)
from faultline.stacks import Stack

from .fakes import FakeEnv, FakePolicy


class Recordings:
    source = "my-demos"
    revision: str | None = "v1"

    def __init__(self, total: int = 10) -> None:
        self.total = total
        self.written: list[DemoCopy] = []

    def count(self) -> int:
        return self.total

    def write(self, copies: Sequence[DemoCopy], out_dir: Path) -> None:
        self.written = list(copies)
        (out_dir / "data.txt").write_text("data", encoding="utf-8")


def _plan(**changes: Any) -> RepairPlan:
    settings: dict[str, Any] = {
        "created_at": "now",
        "stack": "fake",
        "base_policy": PolicyIdentity(name="p", checkpoint="base"),
        "env_identity": EnvIdentity(benchmark="b", task="t"),
        "space": PerturbationSpace(
            name="s",
            version="1",
            axes=(
                PerturbationAxis(
                    name="light", kind=AxisKind.CONTINUOUS, low=0.1, high=2.0, nominal=1.0
                ),
                PerturbationAxis(name="shift", kind=AxisKind.DISCRETE, low=-8, high=8, nominal=0),
            ),
        ),
        "targets": (
            RepairTarget(
                capsule_id="a" * 64,
                failure_mode="timeout",
                seed=0,
                point=PerturbationPoint(values={"light": 0.4}),
            ),
        ),
        "training_ranges": (
            AxisRange(axis="light", low=0.3, high=1.0),
            AxisRange(axis="shift", low=0, high=4),
        ),
        "max_steps": 10,
        **changes,
    }
    return RepairPlan(**settings)


def test_copies_stay_inside_the_plan() -> None:
    plan = _plan()
    copies = choose_copies(plan, 300)
    changed = [c.changes for c in copies if c.changes]
    assert all(plan.trains_on(PerturbationPoint(values=dict(v))) for v in changed)
    assert {v["shift"] for v in changed} == {0, 1, 2, 3, 4}
    assert min(v["light"] for v in changed) < 0.4
    assert [c.demo for c in copies if not c.changes] == list(range(300))
    assert [c.demo for c in copies] == sorted(c.demo for c in copies)


def test_one_plan_always_gives_the_same_copies() -> None:
    assert choose_copies(_plan(), 20) == choose_copies(_plan(), 20)
    assert choose_copies(_plan(), 20) != choose_copies(_plan(created_at="later"), 20)


def test_clean_share() -> None:
    assert changed_copies(206, 0.5) == 206
    assert changed_copies(100, 0.25) == 300
    with pytest.raises(PrepareError, match="above 0"):
        changed_copies(10, 0.0)
    with pytest.raises(PrepareError, match="no demonstrations"):
        choose_copies(_plan(), 0)


def test_lineage_says_where_the_data_came_from(tmp_path: Path) -> None:
    plan, recordings, out = _plan(), Recordings(), tmp_path / "new" / "data"
    lineage = prepare_data(plan, recordings, out)
    saved = RepairLineage.model_validate_json((out / "lineage.json").read_text(encoding="utf-8"))
    assert saved == lineage
    assert lineage.plan_id == content_id(plan)
    assert (lineage.source_data, lineage.source_revision) == ("my-demos", "v1")
    assert lineage.examples == len(recordings.written) == 20
    assert lineage.clean_fraction == 0.5
    with pytest.raises(PrepareError, match="not an empty directory"):
        prepare_data(plan, recordings, out)


def test_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(name="fake", env=FakeEnv(), policy=FakePolicy())
    monkeypatch.setattr(repair, "installed_stack", lambda name: stack)
    plan, out = tmp_path / "plan.json", tmp_path / "data"
    plan.write_text(_plan().model_dump_json(), encoding="utf-8")
    command = ["repair", "prepare", str(plan), "--out", str(out)]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 2
    assert "guides/prepare-training-data" in result.output
    assert not out.exists()
    stack.demonstrations = Recordings()
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output
    assert "10 originals and 10 changed copies, from my-demos" in " ".join(result.output.split())
