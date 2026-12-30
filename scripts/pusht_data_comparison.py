"""Does FaultLine's training data make the difference? Train on it and on ordinary data, and compare.

Runs many episodes at once, which pays off on NVIDIA GPUs. Every episode keeps its own noise, so it
sees the same draws as in `faultline verify`. Commands:

    prepare PLAN {faultline|ordinary} OUT_DIR
    evaluate PLAN CHECKPOINT JOURNAL [--episodes N] [--batch N]
    report PLAN OUT --original J --ordinary J --faultline J
    speed [--seconds N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from faultline.adapters import DemoCopy, Observation
from faultline.experiments.journal import Journal
from faultline.ids import content_id
from faultline.repair import prepare_data
from faultline.repair.verify import _groups  # pyright: ignore[reportPrivateUsage]
from faultline.rollout import POLICY_NOISE_STREAM
from faultline.schema import PerturbationPoint, RepairPlan
from faultline.stats import mcnemar_exact, paired_change

ORDER = ("region", "held-out stronger", "clean", "capsule")
NOISE_BASE = 8_000_000
"""Apart from the noise of `faultline verify`, whose results were known when this was planned."""


def read_plan(path: str) -> RepairPlan:
    return RepairPlan.model_validate_json(Path(path).read_text(encoding="utf-8"))


def prepare(plan_file: str, arm: str, out: str) -> None:
    from faultline_pusht.repair import PushtDemonstrations

    class Unedited(PushtDemonstrations):
        """The same episodes in the same order, but the copies stay unedited."""

        def write(self, copies: Sequence[DemoCopy], out_dir: Path) -> None:
            super().write([DemoCopy(copy.demo, {}) for copy in copies], out_dir)

    demonstrations = Unedited() if arm == "ordinary" else PushtDemonstrations()
    lineage = prepare_data(read_plan(plan_file), demonstrations, Path(out))
    if arm == "ordinary":
        lineage = lineage.model_copy(
            update={
                "method": "control: unedited copies of human demonstrations",
                "clean_fraction": 1.0,
                "settings": {"clean_episodes": lineage.examples, "edited_episodes": 0},
            }
        )
    Path(out, "lineage.json").write_text(lineage.model_dump_json(indent=2) + "\n", encoding="utf-8")


def infer_many(policy: Any, observations: Sequence[Observation], seeds: Sequence[int]) -> Any:
    """`PushtPolicy.infer` for several episodes at once: action chunks (episode, step, 2)."""
    import torch

    from faultline_pusht import N_OBS_STEPS
    from faultline_pusht.policy import CHUNK_SIZE

    model, preprocess, postprocess = policy._model
    count = len(observations)
    pixels = np.concatenate([o.arrays["pixels"] for o in observations])
    agent = np.concatenate([np.array(o.arrays["agent_pos"], np.float32) for o in observations])
    batch = preprocess(
        {
            "observation.image": torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255,
            "observation.state": torch.from_numpy(agent),
        }
    )
    image, state = batch["observation.image"], batch["observation.state"]
    generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
    horizon = model.config.horizon
    with torch.no_grad():
        condition = model.diffusion._prepare_global_conditioning(
            {
                "observation.state": state.reshape(count, N_OBS_STEPS, -1),
                "observation.images": image.reshape(count, N_OBS_STEPS, 1, *image.shape[1:]),
            }
        )
        noise = torch.cat([torch.randn(1, horizon, 2, generator=g) for g in generators])
        # Diffusers draws from one generator per episode when it gets a list.
        actions = model.diffusion.conditional_sample(
            count, global_cond=condition, generator=generators, noise=noise
        )
    first = N_OBS_STEPS - 1
    chunk = actions[:, first : first + CHUNK_SIZE].float()
    flat = postprocess(chunk.reshape(count * CHUNK_SIZE, 2)).cpu().numpy().astype(np.float64)
    return flat.reshape(count, CHUNK_SIZE, 2)


def run_many(
    policy: Any, scenes: Sequence[tuple[int, PerturbationPoint, int]], max_steps: int
) -> list[dict[str, Any]]:
    """Episodes (scene seed, perturbation, noise seed) side by side; same steps as `rollout`."""
    from faultline_pusht.env import PushtEnv

    envs = [PushtEnv() for _ in scenes]
    observations: list[Observation] = []
    for env, (seed, point, _) in zip(envs, scenes, strict=True):
        env.build(env.recipe(point))
        observations.append(env.reset(seed))
    noise = [np.random.default_rng([n, POLICY_NOISE_STREAM]) for _, _, n in scenes]
    results: list[dict[str, Any]] = [{"failed": True, "steps": 0, "best": 0.0} for _ in scenes]
    active = list(range(len(scenes)))
    while active:
        seeds = [int(policy.sample_stochastic_input(noise[i])[0]) for i in active]
        chunks = infer_many(policy, [observations[i] for i in active], seeds)
        running: list[int] = []
        for i, chunk in zip(active, chunks, strict=True):
            result = results[i]
            for action in chunk:
                output = envs[i].step(action)
                observations[i] = output.observation
                result["steps"] += 1
                result["best"] = max(result["best"], float(output.channels["coverage"][0]))
                if output.done or result["steps"] >= max_steps:
                    result["failed"] = not output.success
                    break
            else:
                running.append(i)
        active = running
    for env in envs:
        env.close()
    return results


def load_policy(checkpoint: str) -> Any:
    from faultline_pusht.policy import CHECKPOINT, PushtPolicy

    if checkpoint != "original":
        os.environ["FAULTLINE_POLICY_CHECKPOINT"] = checkpoint
    policy = PushtPolicy()
    if checkpoint == "original" and policy.identity().checkpoint != CHECKPOINT:
        raise SystemExit("unset FAULTLINE_POLICY_CHECKPOINT to run the original policy")
    return policy


def evaluate(plan_file: str, checkpoint: str, journal_file: str, episodes: int, batch: int) -> None:
    plan = read_plan(plan_file)
    policy = load_policy(checkpoint)
    header = {"plan": content_id(plan), "policy": content_id(policy.identity()), "batch": batch}
    journal = Journal(Path(journal_file), dict(header), resume=True)
    numbered = list(enumerate(_groups(plan)))
    for wanted in ORDER:
        number, group = next((n, g) for n, g in numbered if g.name.startswith(wanted))
        for start in range(0, episodes, batch):
            # Fixed batches, so an episode never depends on where a run was interrupted.
            block = range(start, min(start + batch, episodes))
            keys = [f"{wanted}/{i}" for i in block]
            if all(k in journal for k in keys):
                continue
            began = time.time()
            scenes = [
                (
                    group.seed if group.seed is not None else plan.base_seed + i,
                    group.point,
                    NOISE_BASE + 10_000 * number + i,
                )
                for i in block
            ]
            for key, result in zip(keys, run_many(policy, scenes, plan.max_steps), strict=True):
                if key not in journal:
                    journal.record(key, result)
            print(f"{wanted}: {block.stop} of {episodes}, {time.time() - began:.0f}s", flush=True)


def report(plan_file: str, out: str, journals: dict[str, str]) -> None:
    def load(path: str) -> dict[str, dict[str, Any]]:
        lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
        return {e["key"]: e["value"] for e in map(json.loads, lines)}

    runs = {arm: load(path) for arm, path in journals.items()}
    if len({frozenset(r) for r in runs.values()}) != 1:
        raise SystemExit("the three policies did not run the same episodes")
    rows: list[dict[str, Any]] = []
    for wanted in ORDER:
        keys = sorted(k for k in runs["original"] if k.startswith(f"{wanted}/"))
        row: dict[str, Any] = {"group": wanted, "pairs": len(keys)}
        for arm, run in runs.items():
            row[arm] = {
                "failed": sum(run[k]["failed"] for k in keys),
                "mean_best_coverage": float(np.mean([run[k]["best"] for k in keys])),
            }
        for old, new in (
            ("ordinary", "faultline"),
            ("original", "faultline"),
            ("original", "ordinary"),
        ):
            pairs = [(runs[old][k]["failed"], runs[new][k]["failed"]) for k in keys]
            fixed = sum(a and not b for a, b in pairs)
            broken = sum(b and not a for a, b in pairs)
            interval = paired_change(fixed, broken, len(keys))
            row[f"{old}_to_{new}"] = {
                "fixed": fixed,
                "broken": broken,
                "change": (broken - fixed) / len(keys),
                "change_low": interval.low,
                "change_high": interval.high,
                "p_better": mcnemar_exact(fixed, broken),
            }
        rows.append(row)
    text = json.dumps({"plan_id": content_id(read_plan(plan_file)), "groups": rows}, indent=2)
    Path(out).write_text(text + "\n", encoding="utf-8")
    print(text)


def speed(seconds: float) -> None:
    """Time full predictions at several batch sizes, and the simulator. No outcome is reported."""
    from faultline_pusht.env import PushtEnv

    policy = load_policy("original")
    env = PushtEnv()
    env.build(env.recipe(None))
    observation = env.reset(9_000_000)
    began = time.time()
    for _ in range(200):
        env.step(np.array([256.0, 256.0]))
    simulator = (time.time() - began) / 200
    infer_many(policy, [observation], [0])  # load and warm up
    best: tuple[float, int] | None = None
    for batch in (1, 8, 20, 40):
        calls, began = 0, time.time()
        while calls == 0 or time.time() - began < seconds:
            infer_many(policy, [observation] * batch, list(range(batch)))
            calls += 1
        each = (time.time() - began) / calls / batch
        episode = 38 * each + 300 * simulator  # an episode that uses all 300 steps
        best = min(best or (episode, batch), (episode, batch))
        print(f"batch {batch:3d}: {episode:6.1f} s per full-length episode", flush=True)
    assert best is not None
    print(f"best: batch {best[1]}; 100 full-length episodes in {best[0] * 100 / 60:.0f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("plan")
    p.add_argument("arm", choices=["faultline", "ordinary"])
    p.add_argument("out")
    p = commands.add_parser("evaluate")
    p.add_argument("plan")
    p.add_argument("checkpoint", help='a path, or "original"')
    p.add_argument("journal")
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--batch", type=int, default=20)
    p = commands.add_parser("report")
    p.add_argument("plan")
    p.add_argument("out")
    for arm in ("original", "ordinary", "faultline"):
        p.add_argument(f"--{arm}", required=True)
    p = commands.add_parser("speed")
    p.add_argument("--seconds", type=float, default=20)
    a = parser.parse_args()
    if a.command == "prepare":
        prepare(a.plan, a.arm, a.out)
    elif a.command == "evaluate":
        evaluate(a.plan, a.checkpoint, a.journal, a.episodes, a.batch)
    elif a.command == "report":
        arms = {"original": a.original, "ordinary": a.ordinary, "faultline": a.faultline}
        report(a.plan, a.out, arms)
    else:
        speed(a.seconds)


if __name__ == "__main__":
    main()
