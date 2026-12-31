---
title: Reproduction levels
description: How faithfully a failure came back, from an exact replay to not reproduced.
---

"I reproduced it" can mean many things. FaultLine always says which one, with one of four levels:

| Level | What it promises |
| --- | --- |
| `exact_execution_replay` | Every recorded value matched, step by step, within tolerance |
| `trajectory_replay` | The robot and objects moved the same way, but some values differed |
| `statistical_reproduction` | The same failure happens clearly more often than normal, but not step by step |
| `not_reproduced` | None of these |

## What your stack allows

FaultLine never claims more than your stack supports. The [adapter
check](../../guides/connect-your-stack/#check-what-your-stack-supports) measures that:

| Your stack | Best level |
| --- | --- |
| Saves and restores state, repeats exactly, and accepts the noise | Exact replay |
| Saves and restores state, but hides the noise or does not repeat exactly | Same trajectory |
| Only resets to the same starting scene | Statistical |
| None of these | Not reproduced; the evidence is still saved |

A lower level is not a defect. A statistical reproduction is enough to confirm a failure and to check a fix.

## Noise: recorded or fresh

- **Recorded noise** answers "is this the same episode?" Use it to replay and to diagnose.
- **Fresh noise** answers "how often does this happen?" Use it to confirm a failure and to compare policies. One exact
  replay says nothing about that.

## Tolerance

Two numbers count as equal if they differ by less than a tolerance. Each recorded value has its own. On hardware that
rounds differently from run to run, [calibrate](../../guides/replay-and-diagnose/#allow-for-small-rounding-differences)
to measure the right one.
