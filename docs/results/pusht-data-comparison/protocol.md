# Does FaultLine's training data make the difference? Protocol

Committed before any training or test episode it describes.

- **Question:** a policy trained on FaultLine's data fails the saved case less often. Is that because of the
  data, or would the same amount of training on ordinary data do as well?
- **Why it is open:** the [first repair attempt](../pusht-repair.md) and the [second](../pusht-repair-2/protocol.md)
  compare a retrained policy with the original one. Neither has a control.

## Three policies

| Policy | Training data |
| --- | --- |
| Original | none added |
| Ordinary | 206 demonstrations, and the same 206 again, **not edited** |
| FaultLine | 206 demonstrations, and the same 206 again with a random loss of red (0.45 to 1.0) |

Ordinary and FaultLine start from the original checkpoint and share the episodes and their order, 6,000
steps, batch size 64, seed 0, optimizer, schedule, and GPU type. Only the images of the copies differ. Both
are trained anew on Colab, so that no difference comes from the Mac.

## Test episodes

All three policies run the same scenes with the same noise, on one GPU type. The scenes (from seed 2,200,000)
and the noise are new: no earlier run used them. Each policy runs 100 episodes per group,
in batches of 40, in this order:

1. `region`: `red=0.625`, other scenes. **This group answers the question.**
2. `stronger`: `red=0.35`, outside the training range.
3. `clean`: no perturbation.
4. `capsule`: the saved case.

Whether an episode failed is what counts. The best coverage of the target is reported next to it.

## Machine

Training and testing run on Google Colab with [`pusht_data_comparison.py`](https://github.com/SabariIyyappan/FaultLine/blob/v0.3.0/scripts/pusht_data_comparison.py)
and the plan in [`pusht-data-comparison/plan.json`](plan.json). Speed alone chooses the
GPU, from a [speed test](https://github.com/SabariIyyappan/FaultLine/blob/v0.3.0/notebooks/colab/07_pusht_speed_test.ipynb) that shows no outcomes: the first of
T4, L4, and A100 on which all training and testing is expected to take at most 8 hours. Both trainings
and all tests use that GPU type.

## Reading the result

- **FaultLine's data made the difference** if, in `region`, the FaultLine policy fails less often than the
  ordinary one: exact one-sided McNemar test, p at most 0.05. The other groups are reported with intervals
  and do not decide.
- Otherwise the comparison does not show it, and is published as such.
- **What it can find:** if the FaultLine policy fails 30% of these episodes, the test finds the difference in
  96% of cases when the ordinary policy fails 55%, in 86% at 50%, and in 66% at 45%. A small effect can be
  missed.

## Limits known in advance

- One failure, one task, one training run per data set. Training runs differ by chance, and this design cannot
  separate that from the effect of the data.
- The failure is one we caused, and the training images are edited with the same function that causes it.

## Changes before the run

- **2026-12-26, after the speed test and before any training or test episode.** Batches of 40 instead of 20.
  On a T4, a full-length episode took 24.1 s in batches of 20 and 16.5 s in batches of 40, and a training
  step 0.71 s. That is 2.4 hours of training and at most 5.5 hours of testing. Successful episodes end
  early, so we expect 7 to 8 hours in total, and the rule above chooses the **T4**.
