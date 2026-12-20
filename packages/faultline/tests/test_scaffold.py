"""The generated adapter package must work before anyone edits it."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from faultline.bench import run_plain_loop
from faultline.campaign import episode_specs
from faultline.cli import app
from faultline.conformance import check_adapters
from faultline.recorder import Recorder
from faultline.replay import action_replay, policy_rerun
from faultline.scaffold import create_adapter
from faultline.schema import ReproductionLevel
from faultline.stacks import Stack
from faultline.store.index import CapsuleStore


@pytest.fixture
def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Stack]:
    target = create_adapter("my-robot", tmp_path)
    monkeypatch.syspath_prepend(str(target / "src"))
    yield importlib.import_module("faultline_my_robot.stack").make_stack()
    for name in [m for m in sys.modules if m.startswith("faultline_my_robot")]:
        del sys.modules[name]


def test_generated_stack_passes_every_check(stack: Stack) -> None:
    report = check_adapters(stack.env, stack.policy, oracles=stack.oracles)
    assert {c.name: c.status.value for c in report.checks if c.status.value != "pass"} == {}


def test_generated_stack_fails_sometimes_and_replays_exactly(stack: Stack, tmp_path: Path) -> None:
    recorder = Recorder.for_stack(stack, tmp_path / "store", strict=True)
    specs = episode_specs(count=20, base_seed=0, max_steps=stack.max_steps)
    successes = sum(run_plain_loop(stack, spec, recorder) for spec in specs)
    assert 0 < successes < 20
    with CapsuleStore(tmp_path / "store") as store:
        capsule = store.get(store.list()[0].capsule_id)
    exact = ReproductionLevel.EXACT_EXECUTION_REPLAY
    assert action_replay(stack.env, stack.policy, capsule).result.level is exact
    assert policy_rerun(stack.env, stack.policy, capsule).result.level is exact


def test_no_placeholder_is_left(tmp_path: Path) -> None:
    target = create_adapter("arm2-pick", tmp_path)
    files = [p for p in target.rglob("*") if p.is_file()]
    assert target / "src/faultline_arm2_pick/env.py" in files
    for path in files:
        assert "{{" not in path.read_text(encoding="utf-8"), path
        assert "__package__" not in path.as_posix()
        assert path.suffix != ".tmpl"


@pytest.mark.parametrize("name", ["My-Robot", "my_robot", "../up", "1st", "", "a--b"])
def test_bad_names_are_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="invalid stack name"):
        create_adapter(name, tmp_path)


def test_command_creates_once_and_never_overwrites(tmp_path: Path) -> None:
    run = CliRunner().invoke
    arguments = ["adapter", "new", "my-robot", "--out", str(tmp_path)]
    first = run(app, arguments)
    assert first.exit_code == 0, first.output
    assert "faultline adapter check --stack my-robot" in first.output
    edited = tmp_path / "faultline-my-robot/src/faultline_my_robot/env.py"
    edited.write_text("my work", encoding="utf-8")
    second = run(app, arguments)
    assert second.exit_code == 2
    assert "already exists" in second.output
    assert edited.read_text(encoding="utf-8") == "my work"


def test_unknown_stack_is_explained() -> None:
    result = CliRunner().invoke(app, ["adapter", "check", "--stack", "nope"])
    assert result.exit_code == 2
    assert "'nope' is not installed" in result.output
