---
title: Prepare training data
description: Turn a confirmed failure into training data made from your own demonstrations.
---

You need a [named case](../confirm-and-find-the-cause/#give-it-a-name) whose cause is known. The
[tutorial](../../tutorial/#5-prepare-training-data) shows this step on the toy robot.

A failed run shows what goes wrong, not what the robot should have done. The right actions come from your
**demonstrations**: recordings of the task done correctly, usually the ones you trained on. FaultLine
keeps them all and adds copies that look like the failure.

## 1. Choose what to cover

You choose the range, because you know what your robot will meet. It must include the value that fails:

```bash
faultline repair plan <name> --train light=0.3:1.0 --out plan.json
```

`plan.json` records the failure, the range, and how the result will be compared. To test conditions that you keep out
of training, add them now, for example `--held-out dimmer:light=0.2`. The [comparison](../compare-policies/) uses them.

## 2. Say how to write your demonstrations

You do this once per stack. FaultLine decides which one to copy and with which
change; you apply the change and save the result in the format your trainer reads:

<!-- example: demonstrations -->
```python
class MyDemonstrations:
    source = "my-team/cup-demos"
    revision = "v1"  # or None

    def count(self):
        return len(my_recordings)

    def write(self, copies, out_dir):
        for i, copy in enumerate(copies):
            recording = my_recordings[copy.demo]
            # copy.changes is {} for the original, or for example {"light": 0.4}
            images = render_again(recording, copy.changes)
            save_recording(out_dir / f"{i:05d}", images, recording["actions"])
```

`render_again` stands for your own code. Edit the images if the change is a simple one, such as colour
([PushT](https://github.com/SabariIyyappan/FaultLine/blob/main/packages/faultline-pusht/src/faultline_pusht/repair.py)), or repeat the actions in your
simulator with the change applied
([toy stack](https://github.com/SabariIyyappan/FaultLine/blob/main/packages/faultline-mujoco/src/faultline_mujoco/demonstrations.py)).

Add `demonstrations=MyDemonstrations()` to the `Stack` in `stack.py`.

## 3. Make the data

```bash
faultline repair prepare plan.json --out training-data
```

By default half of the examples are unchanged originals; `repair plan --clean-fraction` sets another share.
`lineage.json` records the plan, the failure, and the source.

## Limits

- The cause must be one of the settings in your `perturbation_space`. A failure in the unchanged scene
  needs new demonstrations of that scene.
- The recorded actions must stay correct. That holds for camera, colour, and light. If the change moves
  an object, record new demonstrations instead.

## 4. Train

Use your own trainer, method, and settings. FaultLine does not train and does not need to know how you did it. When you
have a new checkpoint, [compare it with the old one](../compare-policies/).

If you want FaultLine to start your trainer, give your stack a
[`RepairBackend`](../../reference/python-api/#repairbackend) and run
`faultline repair train plan.json --data training-data --out new-checkpoint`. Of the included stacks, only PushT has one.

## Does the data help?

We tested it once on a real policy. We made Diffusion Policy fail on PushT by taking red out of its camera image, then
trained it twice with the same settings. With FaultLine's data it failed 28 of 100 new scenes, and with the same amount
of ordinary data 87. That is one failure that we caused ourselves, on one task. Read
[the full result and its limits](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/results/pusht-data-comparison.md).
