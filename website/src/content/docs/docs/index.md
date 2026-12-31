---
title: What FaultLine is
description: FaultLine captures robot-policy failures so that you can replay them, find their cause, prepare training data, and keep them fixed.
sidebar:
  order: 0
---

When a robot policy fails in simulation, running the same seed again often does not bring the failure back.
The model draws new noise, or something in the setup has changed.

FaultLine saves the failure as a **capsule**: the policy, the scene, the simulator state, the randomness, and
every action. From then on you can work on that one failure until it is fixed.

| Step | What FaultLine does | Command |
| --- | --- | --- |
| Capture | Saves each failed episode | [`capture`](reference/commands/#faultline-capture) or your own loop |
| Replay | Brings the failure back, step by step | [`replay`, `rerun`](guides/replay-and-diagnose/) |
| Diagnose | Finds the first place where a rerun differs | [`diff`](guides/replay-and-diagnose/) |
| Confirm | Checks that the failure is more than chance | [`validate`](guides/confirm-and-find-the-cause/) |
| Find the cause | Finds which changed condition is needed | [`minimize`](guides/confirm-and-find-the-cause/) |
| Prepare data | Makes training data that looks like the failure | [`repair prepare`](guides/prepare-training-data/) |
| Compare | Shows the old and new policy side by side | [`verify`](guides/compare-policies/) |
| Guard | Blocks a later policy that fails the same way again | [`gate`](guides/gate-in-ci/) |

## What stays your job

- **Training.** FaultLine prepares data. How you train, and with what, is up to you.
- **Judging the new policy.** FaultLine shows the evidence. Your team decides whether it is good enough.

## Where to start

- **New here?** [Install FaultLine](install/), then follow the [quickstart](quickstart/). It needs no GPU.
- **Want to see everything once?** The [tutorial](tutorial/) takes one failure from capture to release gate.
- **Have a policy that fails?** [Record failures from your test loop](guides/record-failures/).

## Good to know

- FaultLine runs on your machine. It has no server and sends nothing.
- It works with your policy and your simulator. SmolVLA with LIBERO, Diffusion Policy with PushT, and ManiSkill3
  are [included](reference/stacks/).
- It is an alpha. Commands, the Python API, and the capsule format may change before v1.0.
