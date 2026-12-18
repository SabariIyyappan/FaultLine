from __future__ import annotations

from pathlib import Path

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
