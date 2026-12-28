# Does FaultLine's training data make the difference?

**In this case, yes.** In new scenes with the failure's loss of red, the policy trained on FaultLine's data
failed 28 of 100 episodes. The policy trained for as long on the same amount of ordinary data failed 87,
about as many as the original's 91 (exact one-sided McNemar, p = 1e-15; the committed limit was 0.05).

This is one failure that we caused ourselves, on one task, with one training run per data set.

The rules were committed before any training, in the [protocol](pusht-data-comparison-protocol.md).

- **Policy:** `lerobot/diffusion_pusht` at `046fc28` · **Simulator:** `gym_pusht/PushT-v0`
- **Date:** 2026-12-26 to 2026-12-27 · **Hardware:** Google Colab, T4 · **Code:** commit `82a993d`
- **Raw results:** every episode, the training logs, and the versions are in [`pusht-data-comparison/`](pusht-data-comparison)

## Result

Three policies on the same scenes with the same noise, 100 episodes per group.

- **New scenes, and clean:** 100 different starting scenes, one episode each.
- **The same failure, replayed 100 times:** the one failure that FaultLine saved. Its starting scene and loss of
  red (`red=0.625`) stay the same; only the policy's random noise changes. 90 means that the original policy
  failed in 90 of the 100 replays. The protocol calls this group `capsule`.

| Group | Original failed | Ordinary data failed | FaultLine's data failed | FaultLine against ordinary (95% CI) |
| --- | --- | --- | --- | --- |
| **Same loss, `red=0.625`, new scenes (decides)** | 91 | 87 | **28** | -59 points (-69 to -47) |
| Stronger loss, `red=0.35`, outside the training range | 100 | 96 | **31** | -65 points (-73 to -54) |
| The same failure, replayed 100 times | 90 | 90 | **18** | -72 points (-80 to -61) |
| Clean | 34 | 27 | 31 | +4 points (-7 to +15) |

The average of each episode's best coverage of the target, where 1 is full coverage:

| Group | Original | Ordinary data | FaultLine's data |
| --- | --- | --- | --- |
| Same loss, new scenes | 0.78 | 0.74 | **0.90** |
| Stronger loss | 0.58 | 0.61 | **0.91** |
| The same failure, replayed 100 times | 0.91 | 0.91 | **0.95** |
| Clean | 0.90 | 0.91 | 0.91 |

## What it shows

- **More training alone did not fix this failure.** Ordinary data changed the deciding group by -4 points
  (95% CI -12 to +4), and the replayed failure not at all.
- **FaultLine's data did,** also under a stronger loss of red than any in the training images.
- **No clear cost on clean episodes.** Against the original: -3 points (95% CI -13 to +8). Against ordinary data:
  +4 points (-7 to +15). A loss of up to about 15 points against ordinary data is not ruled out.

## What it does not show

- **Other failures.** We caused this one by changing the camera's colour, and FaultLine edited the training
  images with the same function. Failures found in the wild will not match their training data so well.
- **Failures in which the right actions change,** such as an unusual start or a slipping object. FaultLine
  cannot prepare data for those yet.
- **An advantage over other targeted data.** The control is unedited data. General colour augmentation, which many
  teams use already, was not tested and may do as well here.
- **The spread between training runs.** Each data set was trained on once. The difference is large, but this
  design cannot say how much another run would vary.

## Notes on the run

- All 1,200 episodes are present once. The two training configurations differ only in their folders and data.
- Each training took about 37 minutes, not the 71 that the speed test suggested. We do not know why. The notebook
  refuses any GPU other than a T4 but does not save the GPU's name with the results.
