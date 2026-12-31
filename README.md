<h1><img src="website/src/assets/logo.svg" alt="" width="40" height="40" align="top"> FaultLine</h1>

**Replayable failure capsules for learned robot policies.**

**[Documentation](https://sabariiyyappan.github.io/FaultLine/docs/)** · [Install](https://sabariiyyappan.github.io/FaultLine/docs/install/) · [Quickstart](https://sabariiyyappan.github.io/FaultLine/docs/quickstart/) · [Tutorial](https://sabariiyyappan.github.io/FaultLine/docs/tutorial/) · [Commands](https://sabariiyyappan.github.io/FaultLine/docs/reference/commands/)

![Three robot-arm runs side by side. The original failure times out, a rerun from the seed succeeds, and a rerun from the capsule times out exactly as the original did.](docs/assets/faultline-clip.gif)

A robot policy fails during evaluation. Someone saves the seed. Later the same seed passes, and the
failure is gone. FaultLine saves the failure as a **capsule** that holds the policy, scene, and randomness
needed to repeat it. You can then replay it, find its cause, prepare training data for it, and stop it from
coming back.

It works with your own policy, simulator, and trainer. How you train, and whether the new policy is good
enough, stays up to you.

> **Status: v0.3 (alpha).** APIs and file formats may change before `v1.0`.

## Quickstart

With [uv](https://docs.astral.sh/uv/), from a clone of this repository. No GPU needed:

```bash
uv sync
uv run faultline capture --stack mujoco-toy -p camera_dx=0.03 --episodes 20   # catch some failures
uv run faultline list
uv run faultline rerun <capsule> --seed-only -n 10                            # the seed often loses it
uv run faultline rerun <capsule>                                              # the capsule brings it back
```

The [quickstart](https://sabariiyyappan.github.io/FaultLine/docs/quickstart/) explains each step and how to install without
cloning. The [tutorial](https://sabariiyyappan.github.io/FaultLine/docs/tutorial/) takes one failure all the way to a gate
that keeps it fixed.

## What it does

| Step | Commands |
| --- | --- |
| **Capture** failures | `capture`, or [`faultline.Recorder`](https://sabariiyyappan.github.io/FaultLine/docs/guides/record-failures/) in your own test loop |
| **[Replay](https://sabariiyyappan.github.io/FaultLine/docs/guides/replay-and-diagnose/)** them, and find where a rerun differs | `replay`, `rerun`, `calibrate`, `diff` |
| **[Confirm](https://sabariiyyappan.github.io/FaultLine/docs/guides/confirm-and-find-the-cause/)** that a failure is more than chance, and find its cause | `baseline`, `validate`, `minimize`, `promote` |
| **[Prepare training data](https://sabariiyyappan.github.io/FaultLine/docs/guides/prepare-training-data/)** from your own demonstrations | `repair plan`, `repair prepare` |
| **[Compare](https://sabariiyyappan.github.io/FaultLine/docs/guides/compare-policies/)** the old and new policies | `verify`, `accept` |
| **[Gate](https://sabariiyyappan.github.io/FaultLine/docs/guides/gate-in-ci/)** releases on fixed failures, also as a GitHub Action | `gate` |

## Bring your own stack

| Level | You provide | You get |
| --- | --- | --- |
| **[Record](https://sabariiyyappan.github.io/FaultLine/docs/guides/record-failures/)** | A few calls in your existing test loop | Failure capsules to inspect |
| **[Connect](https://sabariiyyappan.github.io/FaultLine/docs/guides/connect-your-stack/)** | An adapter for your policy and one for your simulator | Everything else |

`faultline adapter new my-robot` creates a working package to edit, and `faultline adapter check` measures what
your stack can really reproduce.

## Evidence

- **After something changed** (hardware, a library version, model timing, or the physics backend), FaultLine
  [reproduced or explained 71 of 72 failures](docs/results/drift-bench.md), against 54 for a hand-built setup
  of seeds and logs.
- **Its training data helped** in our one test. Under the failure's conditions, a policy trained on it
  [failed 28 of 100 episodes](docs/results/pusht-data-comparison.md), against 87 for the same amount of
  ordinary data. We caused that failure ourselves, on one task.

All [results](docs/results), including the ones that failed, have their raw data.

## Limits

- **Simulation only.** A real scene cannot be restored exactly.
- **Causes are found only among the settings your adapter can change**, such as camera or light.
- **Training data can be prepared only when the recorded actions stay right** after the change.
- **No outside team has connected a stack yet.**

## Repository layout

| Path | Purpose |
| --- | --- |
| `packages/faultline` | The core and the command line. It never imports a simulator or model library |
| `packages/faultline-mujoco` | A toy MuJoCo stack: the quickstart, and example adapters |
| `packages/faultline-pusht` | Diffusion Policy on PushT |
| `packages/faultline-lerobot`, `packages/faultline-libero` | SmolVLA and other LeRobot policies, on LIBERO |
| `packages/faultline-maniskill` | A small policy on ManiSkill3, with GPU physics |
| `docs` | [Results](docs/results), [design decisions](docs/adr), and [related projects](docs/acknowledgements.md) |
| `website` | The website and the documentation (`src/content/docs`) |
| `schemas` | JSON Schemas of the file formats |
| `notebooks` | A [Colab quickstart](notebooks/README.md) for SmolVLA on LIBERO |

What comes next is in the [roadmap](ROADMAP.md). To help, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE).
