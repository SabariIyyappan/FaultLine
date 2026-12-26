# One failure, from capture to verified fix: first attempt

**The repair is not verified.** The new checkpoint fails the promoted case far less often (33 to 12 of 40),
but it also failed 6 more clean episodes than the old one (17 to 23 of 40). The rule allows 4 more, so the
verdict is **not shown**.

The steps, limits, and pass rules were committed first, in the [protocol](pusht-repair-protocol.md).

- **Stack:** `pusht`, policy `lerobot/diffusion_pusht` at `046fc28`, simulator `gym_pusht/PushT-v0`
- **Date:** 2026-12-24 to 2026-12-25 · **Hardware:** Apple M5 Mac, model on `mps` · **Code:** commit `1567fe1`
- **Raw results:** [`pusht-repair/`](pusht-repair); local folder paths are shortened

## 1. Capture and validate

The camera lost half its red and was shifted by 4 pixels. The first two failures were rerun 40 times
each with fresh noise. Clean scenes fail 52% of the time, and the bar was 65.2%.

| Capsule | Failed again | Rate (95% CI) | Verdict |
| --- | --- | --- | --- |
| `293223a75304` | 36 of 40 | 90% (77-96%) | Confirmed |
| `911ba53d4886` | 37 of 40 | 92% (80-97%) | Confirmed |

## 2. Minimize

**First candidate, `293223a75304`: not usable.**

| Tried | Failed again | Decision |
| --- | --- | --- |
| No loss of red, shift kept | 0 of 5 | Red is needed |
| No shift, `red=0.5` | 20 of 20 | The shift is irrelevant |
| No perturbation | 0 of 5 | Red is needed |
| `red=0.75` | 27 of 40 | Undecided, so not accepted |
| `red=0.625` | 19 of 20 | Accepted |

The search ended at `red=0.625`. Validated again with fresh noise, that condition failed 33 of 40
times (95% CI 68-91%), which is not clearly above the bar. It is flaky, so the protocol moves on to
the other candidate.

**Second candidate, `911ba53d4886`: usable.**

| Tried | Failed again | Decision |
| --- | --- | --- |
| No loss of red, shift kept | 0 of 5 | Red is needed |
| No shift, `red=0.5` | 20 of 20 | The shift is irrelevant |
| No perturbation | 6 of 20 | Red is needed |
| `red=0.75` | 30 of 40 | Undecided, so not accepted |
| `red=0.625` | 19 of 20 | Accepted |

Validated again with fresh noise, `red=0.625` failed 19 of 20 times (95% CI 76-99%): confirmed. This smaller
condition, `64537f2ad70b`, was promoted as `lost-red`.

The search was interrupted and resumed. Reruns 35 and 36 were recorded twice, because two
processes briefly overlapped. Both copies agree, and each rerun counts once.

## 3. Repair and verify

- **Training:** 412 episodes, all 206 human demonstrations once unchanged and once with a random loss of
  red between 0.45 and 1.0. 3,000 steps, one run, last checkpoint. It took about 2 hours.
- **Verification:** 40 pairs per group, old and new checkpoint on the same scenes and noise. It took
  about 5.5 hours.

| Group | Old failed | New failed | Fixed / broken | Change (95% CI) | Result |
| --- | --- | --- | --- | --- | --- |
| The case, `red=0.625` | 33 of 40 | 12 of 40 | 24 / 3 | -52 points (-70 to -30) | Improved |
| Same loss, other scenes | 35 of 40 | 12 of 40 | 25 / 2 | -57 points (-73 to -36) | Improved |
| Held out: `red=0.35` | 39 of 40 | 21 of 40 | 18 / 0 | -45 points (-59 to -27) | Improved |
| Held out: `blue=0.5` | 32 of 40 | 33 of 40 | 6 / 7 | +2 points (-15 to +20) | No clear change |
| Clean | 17 of 40 | 23 of 40 | 6 / 12 | +15 points (-6 to +34) | Over the 10-point limit |

"Fixed" counts pairs in which only the old checkpoint failed, "broken" those in which only the new one did.

## What it shows

- **The targeted failure improved,** on its own scene, on other scenes, and under a stronger loss of red
  than any in the training data.
- **Clean episodes may have got worse.** The loss is not significant (one-sided p = 0.12), so it may be chance. The
  rule does not accept an observed loss above 10 points, because 40 pairs cannot rule out a real one.
- **The repair is specific.** The other colour did not improve, as the protocol said it might not.

## Limits

- We caused this failure ourselves, by changing the camera's colour, and trained on images edited with
  the same function. It is a test of the workflow, not of a failure found in the wild.
- One policy, one task, one case, one training run.
- The policy fails about half of its clean episodes, so a clean group of 40 pairs is a coarse check.

## Next

The protocol allows for a second attempt, reported next to this one. Its rules are in the
[second protocol](pusht-repair-2-protocol.md), committed before it runs.
