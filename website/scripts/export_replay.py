"""Export one captured PushT failure and its reruns for the website's replay demo.

    .faultline/venvs/pusht/bin/python website/scripts/export_replay.py .faultline/drift-pusht/capsules

What is shown was decided before any rerun, so it is not a picked example:
the first failure the drift bench captured (its lowest seed), and the first of ATTEMPTS seed-only
reruns that succeeds. If none succeeds, the first attempt is exported and the page says so.

Only positions, angles, coverage and outcomes are written: no paths, host names or manifests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from faultline.replay.compare import classify, compare_traces
from faultline.replay.engine import captured_rerun_control, prepare
from faultline.rollout import RolloutControl, rollout
from faultline.store.capsule import read_capsule
from faultline.trace import Trace, TraceRecorder
from faultline_pusht.stack import make_stack

OUT = Path(__file__).parent.parent / "src/data/replay.json"
ATTEMPTS = 5
NOISE_SEED = 1_000_003  # the seeds `faultline rerun --seed-only` uses


def path(trace: Trace) -> dict[str, object]:
    def column(name: str, index: int, digits: int) -> list[float]:
        return [round(float(step.channels[name][index]), digits) for step in trace.steps]

    return {
        "success": trace.success,
        "ended": trace.termination_reason or trace.failure_mode,
        "agentX": column("agent_position", 0, 2),
        "agentY": column("agent_position", 1, 2),
        "blockX": column("block_position", 0, 2),
        "blockY": column("block_position", 1, 2),
        "angle": column("block_angle", 0, 4),
        "coverage": column("coverage", 0, 4),
    }


def main() -> None:
    capsules = [read_capsule(p.parent) for p in Path(sys.argv[1]).glob("*/manifest.json")]
    capsule = min(capsules, key=lambda c: c.manifest.episode.seed)
    prepared = prepare(capsule)
    original, stack = prepared.trace, make_stack()

    def run(name: str, control: RolloutControl) -> Trace:
        recorder = TraceRecorder()
        rollout(
            stack.env, stack.policy, prepared.spec(name), recorder, eval_id="web", control=control
        )
        print(name, recorder.trace.success, len(recorder.trace.steps), flush=True)
        return recorder.trace

    rerun = run("capsule", captured_rerun_control(prepared))
    comparison = compare_traces(original, rerun, capsule.manifest.channels)
    attempts = [
        run(f"seed-only-{i}", RolloutControl(policy_noise_seed=NOISE_SEED + i))
        for i in range(ATTEMPTS)
    ]
    passed = [i for i, trace in enumerate(attempts) if trace.success]
    shown = passed[0] if passed else 0
    data = {
        "capsule": capsule.capsule_id[:12],
        "seed": capsule.manifest.episode.seed,
        "maxSteps": capsule.manifest.episode.max_steps,
        "rerunLevel": classify(comparison).value,
        "rerunMaxError": max(check.max_error for check in comparison.env.values()),
        "attempts": ATTEMPTS,
        "attemptsPassed": len(passed),
        "attemptShown": shown + 1,
        "original": path(original),
        "rerun": path(rerun),
        "seedOnly": path(attempts[shown]),
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print({k: v for k, v in data.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
