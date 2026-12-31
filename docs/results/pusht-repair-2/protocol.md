# One failure, second repair attempt: protocol

Committed before the runs it describes, and after the [first attempt](../pusht-repair.md), which was not
verified: the case improved, but clean episodes failed 15 points more often, and the limit is 10.

- **Question:** does longer training keep the fix without the loss on clean episodes?
- **What changes:** 6,000 training steps instead of 3,000. LeRobot's learning-rate schedule stretches
  with it. We do not know that short training caused the loss; it may also have been chance.
- **What stays:** the case `64537f2ad70b` (`lost-red`), the training range, the held-out conditions, half
  of the training episodes unchanged, batch size 64, seed 0, 40 pairs per group, and the rule of
  [ADR 0015](../../adr/0015-repair-plan-and-verification.md). One training run; the last checkpoint is used.
- **Start:** the original checkpoint, not the first attempt's.

## Fresh test episodes

The first attempt's results led to this one, so its test scenes are not used again. The plan's
`base_seed` moves from 2,000,000 to 2,100,000, which gives new scenes to the region, held-out, and clean
groups. Two consequences:

- The plan has a new ID, and the random losses of red in the training data are drawn from it. They come
  from the same range but are not the same draws.
- The case's own group cannot change: its scene is the case, and `faultline verify` fixes the noise. Its
  40 pairs are the same as in the first attempt.

## Reporting

- The result is published whatever it is, next to the first attempt.
- **This is a second try at the same claim,** and is to be read as one. The clean check is coarse. If
  45% of the pairs disagree, as in the first attempt, a checkpoint that is truly no worse passes it about
  86% of the time, one that is 15 points worse about 36%, and one that is 25 points worse about 8%.
- There is no third attempt under these rules.
- A run that breaks off continues with `--resume`. Training that breaks off starts again.
- **Expected:** the case improves about as much as before. We have no firm expectation for clean episodes.
