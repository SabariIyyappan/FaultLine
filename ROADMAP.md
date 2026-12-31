# Roadmap

## What FaultLine is

A tool for teams that train robot policies. When a policy fails in simulation, FaultLine saves the failure so
that it can be brought back, understood, and kept from returning.

**The core idea:** a failure should not disappear after one unlucky run. The same seed often passes the next
time. A saved failure, a **capsule**, holds what is needed to repeat it.

**The goal:** any team can use it with its own policy, simulator, and trainer.

**Use case:** a policy fails in a test. The team replays that failure, checks that it is more than chance, finds
which setting causes it, and gets training data for it from its own demonstrations. After training, it compares
the old and new policies, and a gate in CI stops the failure from coming back.

## What it does

| Step | Commands |
| --- | --- |
| Capture a failure | `capture`, or the recorder in your own test loop |
| Replay it, and see what changed | `replay`, `rerun`, `diff` |
| Confirm it, and find its cause | `validate`, `minimize`, `promote` |
| Prepare training data | `repair plan`, `repair prepare` |
| Compare policies, and guard the fix | `verify`, `accept`, `gate` |

**What stays with the team:** how to train, which conditions the data covers, and whether a new policy is good
enough. FaultLine is not a trainer, a simulator, or a benchmark.

## Next

1. **Connect a stack that is new to FaultLine**, using only the public documentation: NVIDIA Isaac Lab-Arena with
   the π0.5 policy. What gets in the way is fixed first.
2. **Scale and share:** find failures automatically, watch replays side by side, share capsules, and reuse
   adapter code between simulators ([ADR 0009](docs/adr/0009-shared-engine-layers.md)).
3. **Real robots:** record failures on hardware and measure how often they return. A real scene cannot be
   restored exactly, so FaultLine will not claim exact replay there.

Decisions are in [`docs/adr`](docs/adr), and test results in [`docs/results`](docs/results).
