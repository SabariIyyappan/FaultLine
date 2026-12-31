"""Run the Python examples in the documentation so the guides cannot go stale."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faultline.adapters import DemoCopy, Demonstrations, Observation
from faultline.conformance import HINTS, check_adapters
from faultline.recorder import Recorder
from faultline.replay import policy_rerun
from faultline.schema import ReproductionLevel
from faultline.stacks import Stack
from faultline.store.capsule import LoadedCapsule
from faultline.store.index import CapsuleStore

from .fakes import FakeEnv, FakePolicy
from .test_recorder import ENV, POLICY

DOCS = Path(__file__).parents[3] / "website/src/content/docs/docs"
GUIDE = "\n".join(p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("guides/*.md")))
EXAMPLES: dict[str, str] = dict(
    re.findall(r"<!-- example: (\S+) -->\n```python\n(.*?)```", GUIDE, flags=re.DOTALL)
)


class _GymEnv:
    """A Gymnasium-style environment that never succeeds on even seeds."""

    def reset(self, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
        self.seed, self.t = seed, 0
        return {"state": np.zeros(2)}, {}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.t += 1
        success = self.seed % 2 == 1 and self.t == 5
        return {"state": np.full(2, self.t)}, 0.0, success, False, {"is_success": success}


class _Model:
    def infer(self, request: Any) -> Any:
        if "prompt" in request:
            return {"actions": np.zeros((8, 2)), "noise": np.ones(3)}
        return np.zeros((8, 2))

    def infer_batch(self, observations: list[Any]) -> Any:
        return np.zeros((len(observations), 8, 2))


def _run(name: str, **names: Any) -> dict[str, Any]:
    exec(compile(EXAMPLES[name], f"guide:{name}", "exec"), names)
    return names


def _capsules() -> list[LoadedCapsule]:
    with CapsuleStore(Path("faultline-store")) as store:
        return [store.get(row.capsule_id) for row in store.list()]


@pytest.fixture(autouse=True)
def _in_temporary_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def test_every_example_is_tested() -> None:
    assert set(EXAMPLES) == {
        "single-loop",
        "parallel",
        "model-server",
        "random-policy",
        "for-stack",
        "demonstrations",
        "perturbation-space",
    }


def test_single_loop_example() -> None:
    names = _run("single-loop", env=_GymEnv(), policy=_Model(), MAX_STEPS=12)
    stats = names["recorder"].stats
    assert (stats.finished, stats.capsules, stats.failed_to_record) == (20, 10, 0)
    assert {len(c.steps()) for c in _capsules()} == {12}


def test_parallel_example() -> None:
    names = _run("parallel", envs=[_GymEnv() for _ in range(4)], policy=_Model(), MAX_STEPS=12)
    stats = names["recorder"].stats
    assert (stats.finished, stats.capsules, stats.failed_to_record) == (4, 2, 0)
    assert sorted(c.manifest.episode.seed or 0 for c in _capsules()) == [0, 2]


def test_model_server_example() -> None:
    recorder = Recorder("faultline-store", policy=POLICY, env=ENV, strict=True)
    with recorder.episode() as episode:
        obs = {"image": np.zeros((4, 4, 3), dtype=np.uint8), "state": np.zeros(2)}
        _run("model-server", obs=obs, client=_Model(), episode=episode)
        episode.step(np.zeros(2))
        episode.end(success=False)
    (capsule,) = _capsules()
    assert str(capsule.arrays("observations")["chunk.0.prompt"]) == "pick"
    assert capsule.arrays("stochastic")["chunk.0"].tolist() == [1.0, 1.0, 1.0]


def test_random_policy_example_lets_an_environment_be_checked_alone() -> None:
    policy = _run("random-policy")["policy"]
    report = check_adapters(FakeEnv(), policy, steps=12)
    assert report.passed, [c for c in report.checks if c.status.value == "fail"]
    actions = policy.infer(Observation(arrays={}), None).action_chunk
    assert actions.shape == (4, 2)


def test_for_stack_example_gives_a_replayable_capsule() -> None:
    stack = Stack(name="fake", env=FakeEnv(), policy=FakePolicy(), max_steps=6)

    def run_my_episode(env: Any, policy: Any, observation: Any, episode: Any) -> bool:
        rng = np.random.default_rng(0)
        actions = np.zeros((0, 1))
        for step in range(6):
            if step % 2 == 0:
                output = policy.infer(observation, policy.sample_stochastic_input(rng))
                actions = output.action_chunk
                episode.inference(
                    observation,
                    output.action_chunk,
                    noise=output.stochastic_input,
                    channels=output.channels,
                )
            action = actions[step % 2]
            result = env.step(action)
            observation = result.observation
            episode.step(action, observation, channels=result.channels)
        return False

    _run("for-stack", stack=stack, run_my_episode=run_my_episode)
    (capsule,) = _capsules()
    rerun = policy_rerun(stack.env, stack.policy, capsule)
    assert rerun.result.level is ReproductionLevel.EXACT_EXECUTION_REPLAY


def test_demonstrations_example() -> None:
    saved: dict[str, Any] = {}
    names = _run(
        "demonstrations",
        my_recordings=[{"image": 1.0, "actions": "left"}, {"image": 2.0, "actions": "right"}],
        render_again=lambda recording, changes: recording["image"] * changes.get("light", 1.0),
        save_recording=lambda path, images, actions: saved.update({path.name: (images, actions)}),
    )
    demonstrations: Demonstrations = names["MyDemonstrations"]()
    assert demonstrations.count() == 2
    demonstrations.write([DemoCopy(1, {}), DemoCopy(1, {"light": 0.5})], Path())
    assert saved == {"00000": (2.0, "right"), "00001": (1.0, "right")}


def test_perturbation_space_example() -> None:
    space = _run("perturbation-space")["SPACE"]
    assert space.nominal_point().values == {"light": 1.0, "camera_dx": 0.0}


def test_guide_explains_every_check() -> None:
    explained = set(re.findall(r"^\| `(\w+)` \|", GUIDE, flags=re.MULTILINE))
    assert set(HINTS) <= explained
