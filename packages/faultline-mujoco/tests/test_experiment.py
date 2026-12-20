from __future__ import annotations

from pathlib import Path

import pytest

from faultline.experiments.journal import Journal, JournalMismatchError
from faultline.experiments.reproduction import run_reproduction_experiment
from faultline.schema import ReproductionLevel
from faultline.stacks import load_stack
from faultline.store.index import CapsuleStore


def test_reproduction_experiment_small(tmp_path: Path) -> None:
    stack = load_stack("mujoco-toy")
    with CapsuleStore(tmp_path) as store:
        report = run_reproduction_experiment(
            stack,
            store,
            clean_episodes=4,
            discovery_episodes=4,
            attempts=2,
            max_capsules_per_pool=2,
        )
    stack.close()
    assert [p.pool for p in report.pools] == ["evaluation", "discovery"]
    discovery = report.pools[1]
    assert discovery.episodes == 4
    for outcome in discovery.capsules:
        assert outcome.action_replay_level is ReproductionLevel.EXACT_EXECUTION_REPLAY
        assert outcome.captured_rerun_level is ReproductionLevel.EXACT_EXECUTION_REPLAY
    assert discovery.seed_only_reproduction.trials == discovery.evaluated * 2
    assert report.assumptions

    capsules = [c for p in report.pools for c in p.capsules]
    assert len(capsules) >= 2
    used = [c.noise_seed + attempt for c in capsules for attempt in range(c.attempts)]
    assert len(set(used)) == len(used), "failures must not share policy noise seeds"
    for c in capsules:
        assert len(c.seed_only_reproduced) == len(c.fresh_noise_reproduced) == c.attempts
        assert sum(c.seed_only_reproduced) == c.seed_only_hits
        assert sum(c.fresh_noise_reproduced) == c.fresh_noise_hits


class _InterruptedError(Exception):
    pass


@pytest.mark.parametrize("stop_after", [3, 9])
def test_interrupted_experiment_resumes_to_the_same_report(tmp_path: Path, stop_after: int) -> None:
    def run(root: Path, *, resume: bool = False, stop: int | None = None, attempts: int = 1):
        messages: list[str] = []

        def progress(message: str) -> None:
            messages.append(message)
            if stop is not None and len(messages) == stop:
                raise _InterruptedError

        stack = load_stack("mujoco-toy")
        try:
            with CapsuleStore(root) as store:
                report = run_reproduction_experiment(
                    stack,
                    store,
                    clean_episodes=4,
                    discovery_episodes=4,
                    attempts=attempts,
                    max_capsules_per_pool=2,
                    resume=resume,
                    progress=progress,
                )
        finally:
            stack.close()
        return report, messages

    def comparable(report: object) -> object:
        data = report.model_dump(mode="json")  # type: ignore[attr-defined]
        for pool in data["pools"]:
            for capsule in pool["capsules"]:
                del capsule["capsule_id"]  # includes the capture time
        return data

    expected, all_messages = run(tmp_path / "whole")
    assert all("h left" in message for message in all_messages)
    assert "at most 0.0h left" in all_messages[-1]
    assert len(all_messages) > stop_after, "the interruption must land inside the run"
    with pytest.raises(_InterruptedError):
        run(tmp_path / "cut", stop=stop_after)
    with pytest.raises(JournalMismatchError, match="attempts"):
        run(tmp_path / "cut", resume=True, attempts=2)
    resumed, messages = run(tmp_path / "cut", resume=True)
    assert comparable(resumed) == comparable(expected)
    assert messages[0].startswith(f"resuming: {stop_after} finished steps")
    assert len(messages) - 1 == len(all_messages) - stop_after


def test_journal_drops_a_line_cut_short_by_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    Journal(path, {"seed": 0}, resume=False).record("a", 1)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "b", "va')
    journal = Journal(path, {"seed": 0}, resume=True)
    assert "a" in journal
    assert "b" not in journal
    journal.record("b", 2)
    assert Journal(path, {"seed": 0}, resume=True)["b"] == 2
    assert len(Journal(path, {"seed": 0}, resume=False)) == 0
