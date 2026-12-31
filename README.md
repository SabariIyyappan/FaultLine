<h1><img src="website/src/assets/logo.svg" alt="" width="40" height="40" align="top"> FaultLine</h1>

**Replayable failure capsules for learned robot policies.**

**[Documentation](https://sabariiyyappan.github.io/FaultLine/docs/)** · [Install](https://sabariiyyappan.github.io/FaultLine/docs/install/) · [Quickstart](https://sabariiyyappan.github.io/FaultLine/docs/quickstart/) · [Tutorial](https://sabariiyyappan.github.io/FaultLine/docs/tutorial/) · [Commands](https://sabariiyyappan.github.io/FaultLine/docs/reference/commands/)

![Three robot-arm runs side by side. The original failure times out, a rerun from the seed succeeds, and a rerun from the capsule times out exactly as the original did.](docs/assets/faultline-clip.gif)

A robot policy fails during evaluation. Someone saves the seed. Later the same seed passes, and the
failure is gone. FaultLine fixes that loop: it captures a failure as a versioned **failure capsule**
holding the policy, environment, scene state, and randomness needed to reproduce it, then lets you
replay it, rerun it, find where reproduction diverges, and turn it into a regression test.

```
rollout fails ─► capture capsule ─► action replay ─► policy rerun ─► first divergence
                                            │                               │
                                            └──── reproduction level ◄──────┘
```

> **Status: v0.3 (alpha).** Capture, replay, rerun, divergence diagnosis, and the adapter
> conformance kit work end to end on a toy MuJoCo stack, on SmolVLA with LIBERO, on Diffusion
> Policy with PushT, and on ManiSkill3 with GPU physics. In the [drift bench](docs/results/drift-bench.md),
> after a change of hardware, library version, model timing, or physics backend, it reproduced or
> explained 71 of 72 failures, against 54 for a hand-built setup of seeds and logs.
>
> FaultLine also validates and minimizes failures, prepares training data for them, compares checkpoints,
> and gates releases on fixed failures. On PushT, with one failure we caused ourselves, a policy trained on
> its data [failed 28 of 100 episodes, against 87 for the same amount of ordinary
> data](docs/results/pusht-data-comparison.md). Training data can be prepared only for changes
> that keep the right actions the same, such as camera, colour, or light.
>
> APIs and the capsule schema may change before `v1.0`.
> See the [project plan](faultline-plan.md) for the full design.

## Quickstart

With [uv](https://docs.astral.sh/uv/), from a clone of this repository. No GPU needed:

```bash
uv sync
uv run faultline capture --stack mujoco-toy -p camera_dx=0.03 --episodes 20   # catch some failures
uv run faultline list
uv run faultline rerun <capsule> --seed-only -n 10                            # the seed often loses it
uv run faultline rerun <capsule>                                              # the capsule brings it back
```

The [quickstart](https://sabariiyyappan.github.io/FaultLine/docs/quickstart/) explains each step and how to install without cloning. The
[tutorial](https://sabariiyyappan.github.io/FaultLine/docs/tutorial/) takes one failure all the way: is it more than chance, what causes it, training data, old and
new policy side by side, and a gate that keeps it fixed.

## What works today

| Capability | Command | Notes |
| --- | --- | --- |
| Capture failures as content-addressed capsules | `capture` | Two-sided join validation, ring buffer, scene snapshots, captured noise and perturbation draws |
| Record failures from your own test loop | `faultline.Recorder` | Parallel episodes; never interrupts the loop; claims only what was recorded |
| Action replay | `replay` | Restores the scene and feeds back recorded actions |
| Policy rerun | `rerun` | Captured noise, fresh noise, or a seed-only baseline, with Wilson intervals |
| Honest reproduction levels | all | Capped by the capsule's capabilities; statistical claims need a reference failure rate |
| Divergence diagnosis | `calibrate`, `diff` | Causal-order first divergence, confirmed by substituting the original values |
| Validation | `baseline`, `validate` | Fresh-noise reruns and exact tests against the clean failure rate |
| Minimization and promotion | `minimize`, `promote`, `retire` | Finds the perturbation a failure needs, then keeps it as a named case |
| Training data and comparison | `repair`, `verify`, `accept` | [Prepares training data](https://sabariiyyappan.github.io/FaultLine/docs/guides/prepare-training-data/) from your demonstrations; you train; old and new checkpoint side by side on the same episodes; your team decides ([does the data help?](docs/results/pusht-data-comparison.md)) |
| Release gate | `gate` | Reruns accepted fixes, reports clean episodes; passed, blocked, or cannot tell; also a [GitHub Action](https://sabariiyyappan.github.io/FaultLine/docs/guides/gate-in-ci/) ([PushT](docs/results/pusht-gate.md)) |
| Adapter conformance | `adapter check` | Measures capabilities instead of trusting declarations; gates CI |
| Evidence | `experiment reproduction` | Capsule vs seed-only reproduction ([toy](docs/results/toy-reproduction-v0.1.md), [SmolVLA on LIBERO](docs/results/libero-smolvla-reproduction-seed0.md), [Diffusion Policy on PushT](docs/results/pusht-diffusion.md)) |

## Bring your own stack

FaultLine is meant for your own policy and benchmark. There are two levels:

| Level | You provide | You get | Status |
| --- | --- | --- | --- |
| 1. Record | A few calls in your existing test loop | Failure capsules to inspect | Works today |
| 2. Connect | A policy adapter and an environment adapter | Replay, reruns, and divergence diagnosis | Works today |

```python
recorder = Recorder("faultline-store", policy=PolicyIdentity(...), env=EnvIdentity(...))
with recorder.episode(observation=obs, seed=7) as episode:
    ...  # your loop, plus episode.inference(obs, chunk) and episode.step(action, obs)
    episode.end(success=success)
```

**Start here: [Record failures from your test loop](https://sabariiyyappan.github.io/FaultLine/docs/guides/record-failures/).** `faultline adapter new my-robot`
creates a working adapter package to edit.

To get replays and everything after them, [connect your stack](https://sabariiyyappan.github.io/FaultLine/docs/guides/connect-your-stack/) with two small adapters.
FaultLine's core never imports a simulator or model library, and `faultline adapter check` measures what your stack can
honestly reproduce.

## Principles

- **Reproducibility first.** FaultLine is not another benchmark or dashboard; it makes individual
  failures reproducible and debuggable.
- **Honest reproduction levels.** Every result says whether it was an exact replay, a trajectory
  replay, a statistical reproduction, or not reproduced.
- **Bring your own stack.** Policies, simulators, robots, runners, and trainers integrate through
  public adapter contracts. SmolVLA, LIBERO, and LeRobot are the reference stack, not assumptions in
  the core.
- **Local-first.** No hosted service, no telemetry. W&B and the Hugging Face Hub are optional mirrors.
- **Safe to share.** Capsules never contain executable formats such as pickle.

## How FaultLine relates to other tools

FaultLine aims to be one tool for a robot-policy failure, from the evaluation run to the release
gate. Several open-source projects solve parts of this well, and FaultLine takes in their ideas,
with credit ([acknowledgements](docs/acknowledgements.md)). What none of them does, as checked on
2026-12-20, is put a simulator back in a recorded state, rerun the policy with its recorded noise,
check that a restore really works, or find where a rerun first diverged.

| Project | Strength | Re-executes a failure? | Locates first divergence? | Checks restore works? |
| --- | --- | --- | --- | --- |
| [Inspect Robots](https://github.com/robocurve/inspect-robots) | Eval framework, schema-versioned records, real robots | No | No | No |
| [vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness) | Reproducible VLA benchmark runs | No | No | No |
| [Provael](https://github.com/provael/provael) | Red-teaming with paired statistics | No | No | No |
| [robogate](https://github.com/davore/PhysicalAIInfra) | Incident-to-regression gate | Open loop, actions only | No | No |
| [policy-diff](https://github.com/saksham18kukreja/policy-diff) | Paired policy comparison | No | No | No |
| [Rollout Doctor](https://github.com/VaishGajaraj/rollout-doctor) | Diagnostics on eval recordings | No | No | No |

## Repository layout

| Path | Purpose |
| --- | --- |
| `packages/faultline` | Stack-agnostic core and CLI |
| `packages/faultline-mujoco` | Toy MuJoCo reference stack and example adapters |
| `packages/faultline-lerobot` | Adapter for LeRobot policies such as SmolVLA |
| `packages/faultline-libero` | Adapter for LIBERO, and the SmolVLA + LIBERO stack |
| `packages/faultline-pusht` | Adapter for PushT, and the Diffusion Policy + PushT stack |
| `website` | The website and the documentation (`src/content/docs`) |
| `docs/results` | Published experiment results with raw JSON |
| `docs/adr` | Architecture decision records |
| `schemas` | Generated JSON Schemas for the public contracts |
| `faultline-plan.md` | Product and architecture plan |

## Development

```bash
uv sync                      # create the environment
uv run pytest                # tests
uv run ruff check            # lint
uv run pyright               # type-check
uv run lint-imports          # architectural boundaries
uv run faultline --help      # CLI
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.

## License

[Apache-2.0](LICENSE).
