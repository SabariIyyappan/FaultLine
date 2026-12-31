---
title: Quickstart
description: Catch a robot failure, watch the seed lose it, and bring it back exactly. No GPU needed.
---

In a few minutes you will catch a failure, see that the seed alone does not bring it back, and then replay it
exactly.

[Install FaultLine with the toy robot](../install/) first. The toy robot pushes a block onto a target. It sees the
table through a camera, and its policy adds random noise to every action, as many learned policies do.

## 1. Catch some failures

Run 20 episodes with the camera moved 3 cm to the side:

```bash
faultline capture --stack mujoco-toy -p camera_dx=0.03 --episodes 20
```

```text
…
eval-9ecf382a2735: 14/20 episodes succeeded
  164bcb38c6fa  ep-00004  FAIL  block_off_table
  e23dab7dc0d1  ep-00005  FAIL  block_off_table
…
```

Every failed episode is now a capsule in the folder `.faultline`. The first column is its ID. Yours will be
different, so replace `<capsule>` below with one of your own. The first six characters are enough.

:::note
FaultLine also says that it uses *declared* capabilities. That is fine here.
[Checking a stack](../guides/connect-your-stack/#check-what-your-stack-supports) measures them.
:::

## 2. Look at one

```bash
faultline list
faultline show <capsule>
```

```text
capsule   673c06c9b58f3b62b5ef7adf6388bcc5b7e31caf38082811c7a7c2e1c0d0560d
state     candidate
policy    toy-vision-pusher (faultline-mujoco@0.3.0)
env       faultline-toy/push-block init=init-7
episode   seed=17 steps=79
perturb   {"camera_dx": 0.03}
outcome   failure: block_off_table
…
```

The policy pushed the block off the table after 79 steps.

## 3. Try the seed alone

This is what you would do without FaultLine: set the same seed and run again. Try it ten times.

```bash
faultline rerun <capsule> --seed-only -n 10
```

```text
seed_only: not_reproduced
  reproduced failure mode in 4/10 (95% CI 0.17-0.69)
```

The failure came back only 4 times. The seed repeats the scene, but not the noise the policy drew.

## 4. Bring it back from the capsule

```bash
faultline rerun <capsule>
```

```text
policy_rerun: exact_execution_replay
  reproduced failure mode in 1/1 (95% CI 0.21-1.00)
```

The policy ran again, this time with its recorded noise, and every step matched. You can also leave the policy out
and play back its recorded actions:

```bash
faultline replay <capsule>
```

```text
action replay: exact_execution_replay
  outcome matched, steps 79/79
  sim_state      max error 0 (tol 1e-09) ok
  pusher_pos     max error 0 (tol 1e-09) ok
  block_pos      max error 0 (tol 1e-09) ok
  image          max error 0 (tol 0) ok
```

`max error 0` means that the simulator went through exactly the same states.

## Next

- [Tutorial](../tutorial/): take one failure all the way to a guarded fix.
- [Record failures from your test loop](../guides/record-failures/): use FaultLine on your own robot.
- [Reproduction levels](../concepts/reproduction-levels/): what `exact_execution_replay` promises.
