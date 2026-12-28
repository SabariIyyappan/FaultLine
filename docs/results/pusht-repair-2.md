# One failure, from capture to verified fix: second attempt

**The repair passed the rules set before the run.** The new checkpoint fails the promoted case far less
often (33 to 11 of 40) and fails as many clean episodes as the old one (11 of 40 each). The verdict is
**verified**, under the rule of [ADR 0015](../adr/0015-repair-plan-and-verification.md).

Read it as a second try at the same claim, after a [first attempt](pusht-repair.md) that did not pass. It
does not prove that the new checkpoint is as good as the old one on clean episodes: 40 pairs still allow
for a loss of up to about 19 points. It also does not show that FaultLine's data made the difference; the
[data comparison](pusht-data-comparison-protocol.md) tests that.

The rules were committed first, in the [second protocol](pusht-repair-2-protocol.md).

- **Stack:** `pusht`, policy `lerobot/diffusion_pusht` at `046fc28`, simulator `gym_pusht/PushT-v0`
- **Date:** 2026-12-25 to 2026-12-26 · **Hardware:** Apple M5 Mac, model on `mps` · **Code:** commit `1567fe1`
- **Raw results:** [`pusht-repair-2/`](pusht-repair-2); local folder paths are shortened

## What changed

6,000 training steps instead of 3,000, and new scenes for every group except the case itself. The case,
the training range, the held-out conditions, and the rule stayed the same. Training took about 3.6 hours.

## Result

40 pairs per group, old and new checkpoint on the same scenes and noise.

| Group | Old failed | New failed | Fixed / broken | Change (95% CI) | Result |
| --- | --- | --- | --- | --- | --- |
| The case, `red=0.625` | 33 of 40 | 11 of 40 | 23 / 1 | -55 points (-70 to -35) | Improved |
| Same loss, other scenes | 35 of 40 | 13 of 40 | 24 / 2 | -55 points (-71 to -34) | Improved |
| Held out: `red=0.35` | 40 of 40 | 11 of 40 | 29 / 0 | -72 points (-84 to -54) | Improved |
| Held out: `blue=0.5` | 34 of 40 | 28 of 40 | 9 / 3 | -15 points (-31 to +2) | No clear change |
| Clean | 11 of 40 | 11 of 40 | 8 / 8 | 0 points (-19 to +19) | Within the 10-point limit |

"Fixed" counts pairs in which only the old checkpoint failed, "broken" those in which only the new one did.

## Next to the first attempt

| Group | First attempt, 3,000 steps | Second attempt, 6,000 steps |
| --- | --- | --- |
| The case | 33 to 12 | 33 to 11 |
| Same loss, other scenes | 35 to 12 | 35 to 13 |
| `red=0.35` | 39 to 21 | 40 to 11 |
| `blue=0.5` | 32 to 33 | 34 to 28 |
| Clean | 17 to 23 | 11 to 11 |

- **The fix held again,** in both attempts and on two sets of scenes.
- **We cannot say that longer training removed the clean loss.** The scenes are different, and the old
  checkpoint alone went from 17 to 11 clean failures between the two sets. Chance can explain that much.

## Limits

- We caused this failure ourselves, by changing the camera's colour, and trained on images edited with
  the same function. It is a test of the workflow, not of a failure found in the wild.
- One policy, one task, one case, and one training run per attempt.
- The case's own 40 pairs use the same scene and noise in both attempts, so they are not independent.
- With two attempts, the chance that at least one passes the clean rule by luck is higher than with one.
- The Mac slept for about 15.5 hours during verification. The run continued where it had stopped.

There is no third attempt. Since [ADR 0017](../adr/0017-report-and-accept.md), `faultline verify` reports
such a comparison without a verdict, and the team decides.
