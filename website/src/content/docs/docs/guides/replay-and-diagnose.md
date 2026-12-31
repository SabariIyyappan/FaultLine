---
title: Replay a failure and find what changed
description: Bring a captured failure back, and find the first place where a rerun differs from it.
---

Use this when you want to see a failure again, or when a failure that you captured no longer happens on another
machine, library version, or checkpoint.

## Choose how to repeat it

| Question | Command | What it does |
| --- | --- | --- |
| Does the simulator repeat? | `faultline replay <capsule>` | Plays back the recorded actions. The policy does not run |
| Does the policy do it again? | `faultline rerun <capsule>` | Runs the policy with its recorded noise |
| How often does it happen? | `faultline rerun <capsule> --fresh-noise -n 20` | Runs the policy with new noise each time |
| What would the seed alone give? | `faultline rerun <capsule> --seed-only -n 10` | Resets from the seed, without the capsule's state or noise |

Each answer names a [reproduction level](../../concepts/reproduction-levels/), from an exact replay down to not
reproduced.

With fresh noise, FaultLine claims a reproduction only if you say how often the policy normally fails. A failure then
counts if it happens clearly more often than that:

```bash
faultline rerun <capsule> --fresh-noise -n 20 --reference-rate 0.05
```

```text
policy_rerun: statistical_reproduction
  reproduced failure mode in 10/20 (95% CI 0.30-0.70)
```

To decide whether a failure is worth fixing, use [`validate`](../confirm-and-find-the-cause/) instead. It measures the
normal rate for you.

## Find what changed

If a rerun does not match, ask where it started to differ:

```bash
faultline diff <capsule>
```

Here the capsule was recorded with one checkpoint, and someone reran it with another by mistake:

```text
Verdict: explained
First divergence: model_input (model_input) at step 0, error 0.119 > tolerance 0. Cause: model_input
(model_input) at step 0, error 0.119 > tolerance 0, confirmed by substitution.
 * step 0    model_input        model_input          error 0.119 (tol 0)
   step 0    predicted_chunk    predicted_action     error 0.046 (tol 0)
   step 0    executed_action    executed_action      error 0.00864 (tol 0)
   step 0    sim_state          scene_state          error 0.0208 (tol 0)
   step 0    pusher_pos         robot_object_state   error 9.78e-05 (tol 0)
   step 2    image              observation          error 23 (tol 0)
   step 19   block_pos          robot_object_state   error 0.000996 (tol 0)
Reset check: the environment's own reset gives the saved start, also after use.
```

Read it from the top. The scene was the same, but what the model received was already different at step 0. Everything
below follows from that. So look at the preprocessing, not at the simulator.

*Confirmed by substitution* means that FaultLine put the recorded value back at that point, and the difference went
away.

| Verdict | Meaning |
| --- | --- |
| `reproduced` | The failure came back |
| `explained` | It did not, and FaultLine confirmed the cause |
| `unexplained` | It did not, and the cause was not confirmed |

The *reset check* tests your simulator's own `reset`. A replay does not use it, so a broken reset would otherwise stay
hidden.

To check only the simulator, without the policy, use `--mode action_replay`.

## Allow for small rounding differences

GPUs often give slightly different numbers on each run. Measure how large that is on your machine, so that `diff` does
not report it as a cause:

```bash
faultline calibrate --stack my-robot
```

It replays a few episodes and saves a tolerance for each recorded value. `diff` uses the latest one. Calibrate again
after changing the machine or a library.

## When FaultLine refuses

A capsule can only be replayed if the evidence is there. If something is missing, FaultLine says what, for example that
no simulator snapshot was recorded. See [Troubleshooting](../../help/troubleshooting/#replaying-is-not-possible).
