---
title: "Tutorial: from a failure to a guarded fix"
description: Follow one failure through every step of FaultLine, from capture to a release gate, on a toy robot.
---

This tutorial uses every main feature of FaultLine once. You catch a failure, find its cause, prepare training data,
compare a new policy with the old one, and set up a gate that keeps the failure from coming back. It takes about ten
minutes on a laptop.

[Install FaultLine with the toy robot](../install/) first, and work in an empty folder. IDs in the output will differ
from yours.

## 1. Catch a failure

Suppose the lights in your lab are dim, and the camera was bumped by 2 mm. Run one episode like that:

```bash
faultline capture --stack mujoco-toy -p light=0.08 -p camera_dy=0.002 --episodes 1
```

```text
episode 1/1: timeout after 150 steps
eval-ca759e3c94af: 0/1 episodes succeeded
  417d4cecd6b3  ep-00000  FAIL  timeout
```

The robot ran out of time. Is it the light, the camera, or bad luck?

## 2. Check that it is more than chance

Policies sometimes fail in a normal scene too. Measure how often, then rerun your failure with fresh noise:

```bash
faultline baseline --stack mujoco-toy
faultline validate <capsule>
```

```text
baseline 41cd901f4b08: 1/50 clean episodes failed
  block_off_table    1/50
…
417d4cecd6b3  validated: failed again in 5/5 reruns (95% CI 0.57-1.00); clean rate 0.00, needed above 0.10.
```

The normal scene never timed out, and this one timed out every time. The failure is real.

## 3. Find the cause

You changed two things. `minimize` finds out which ones the failure needs:

```bash
faultline minimize <capsule>
```

```text
remove camera_dy -> 0.0: failed again in 5/5, still fails
remove light -> 0.8: failed again in 0/40, needed
shrink light -> 0.44: failed again in 0/40, needed
shrink light -> 0.26: failed again in 0/40, needed
shrink light -> 0.17: failed again in 5/5, still fails
54b70dc4ff8f: failed again in 5/5 reruns, validated
417d4cecd6b3  minimized: camera_dy=0.002, light=0.08 -> light=0.17; validated again: …
smaller condition: 54b70dc4ff8f
```

The bumped camera does not matter. The dim light does, and a light of 0.17 is already enough. FaultLine saved this
simpler failure as a new capsule.

## 4. Give it a name

```bash
faultline promote <smaller-capsule> --name dim-light
```

The failure is now a named case. You can write `dim-light` wherever a command wants a capsule.

## 5. Prepare training data

You choose the range of light that the data should cover. It must include the value that fails. Here it runs from 0.1
up to the normal 0.8. One darker condition is kept out of training, to test later:

```bash
faultline repair plan dim-light --train light=0.1:0.8 --held-out dimmer:light=0.08 --out plan.json
faultline repair prepare plan.json --out training-data
```

```text
plan f269e1c63622: 1 capsules, 40 pairs a group
12 examples in training-data: 6 originals and 6 changed copies, from faultline-toy/successful-runs
```

FaultLine took six successful runs, kept them, and added six copies with other light. The actions stay the same, only
the pictures change. `training-data/lineage.json` records where everything came from.

## 6. Train a new policy

This step is yours: use your own trainer on `training-data`.

The toy policy is not a neural network. Its "weights" are two numbers that say how red and how bright a pixel must be
to count as the block. So here you write a new checkpoint by hand, one that also sees the block in dim light:

```bash
echo '{"min_red": 6, "min_contrast": 5}' > good.json
```

## 7. Compare the old and the new policy

```bash
faultline verify plan.json --checkpoint good.json
```

```text
  capsule 54b70dc4ff8f     failed  40 -> 0   of 40  clearly better  (change -100%, 95% CI -100% to -87%)
  region 54b70dc4ff8f      failed  38 -> 0   of 40  clearly better  (change -95%, 95% CI -100% to -80%)
  held-out dimmer          failed  40 -> 0   of 40  clearly better  (change -100%, 95% CI -100% to -87%)
  clean                    failed   0 -> 1   of 40  not clear  (change +2%, 95% CI -4% to +9%)
```

(The output also lists which episodes were fixed or newly broken.)

- **capsule:** the failure itself, 40 times.
- **region:** the same light in other scenes.
- **held-out:** the darker light that you kept out of training.
- **clean:** normal scenes. One more failure in 40 can be chance.

FaultLine gives no verdict. Whether this is good enough is your decision. If it is, record it:

```bash
faultline accept dim-light --note "Works in dim light"
```

```text
accepted: failed 40 -> 0 of 40
```

## 8. Keep it fixed

From now on, `gate` checks any later checkpoint for this failure:

```bash
faultline gate --stack mujoco-toy --checkpoint good.json
```

```text
Gate: passed
  dim-light                still fixed: failed 0 of 10 (bar 50%)
  clean episodes           reported only: 0 -> 0 of 40 failed (+0%, 95% CI -5% to +5%)
```

Now try the original policy, as if someone had shipped it again by mistake:

<!-- exit: 1 -->
```bash
faultline gate --stack mujoco-toy --checkpoint faultline-mujoco@0.3.0
```

```text
Gate: blocked
  dim-light                the failure is back: failed 10 of 10 (bar 50%)
  clean episodes           reported only: 0 -> 0 of 40 failed (+0%, 95% CI -5% to +5%)
```

It exits with code 1, so a CI job stops here.

## What you did

You turned one failed episode into a known cause, a set of training data, and a check that runs on every new policy.
On a real robot the steps are the same. Start with
[recording failures from your test loop](../guides/record-failures/).

For a real policy, see how this went for
[Diffusion Policy on PushT](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/results/pusht-data-comparison.md): with the camera's loss of red, a
policy trained on FaultLine's data failed 28 of 100 episodes, against 87 with the same amount of ordinary data.
