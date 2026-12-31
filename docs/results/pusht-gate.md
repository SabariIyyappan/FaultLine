# Gating PushT checkpoints on a fixed failure

**Both answers are the expected ones.** `faultline gate` blocked the original checkpoint, because the fixed
failure is back (10 of 10 reruns failed), and passed the repaired one (13 of 40, against a bar of 55%).

A first run tested nothing because of a bug in FaultLine. It is reported below.

The rules were committed first, in the [protocol](pusht-gate/protocol.md), and amended once, before the
case had any result.

- **Case:** `lost-red`, from the [second PushT repair](pusht-repair-2.md)
- **Stack:** `pusht`, policy `lerobot/diffusion_pusht` at `046fc28`, simulator `gym_pusht/PushT-v0`
- **Date:** 2026-12-26 to 2026-12-27 · **Hardware:** Apple M5 Mac, model on `mps` · **Code:** the fix of PR #15
- **Raw results:** [`pusht-gate/`](pusht-gate); local folder paths are shortened

## Result

| Candidate | Expected | Gate | `lost-red` | Clean episodes, reported only |
| --- | --- | --- | --- | --- |
| The original | blocked | **blocked** | failed 10 of 10 | 14 to 14 of 40 (the same checkpoint) |
| The repaired one | passed | **passed** | failed 13 of 40 | 14 to 11 of 40 (-8 points, 95% CI -27 to +13) |

The repaired checkpoint was undecided after 5, 10, and 20 reruns (1, 3, and 8 failures) and passed at the last
look, 40. It would still have passed with 14 failures; with 15 the answer would have been "cannot tell".

## Time

| Gate | The case | Clean episodes |
| --- | --- | --- |
| The original | 9 min | 32 min |
| The repaired one | 22 min | 62 min |

Clean episodes take most of the time and do not decide by default; fewer `--clean-episodes` make the
gate faster. The clean times are from the first run. The second gate ran the original's clean episodes again
as its reference: results of a checkpoint judged earlier as a candidate are not reused.

## The first run

On 2026-12-26 both gates answered "cannot tell" without rerunning the case. Reports had gained fields
([ADR 0017](../adr/0017-report-and-accept.md)), and the store compared a saved report's ID with the new format,
so it refused the evidence of the fix. The gate did not pass a checkpoint it could not test, but a test with
a report from an older version would have caught the bug earlier. There is one now.

The second run used the fixed code, the same rule and noise, and the clean episodes of the first run.

## Limits

- The repaired checkpoint also set the bar, so this shows that the gate does not block it falsely, not how it
  treats a later, independent checkpoint.
- The original is the checkpoint the failure was found on, not a new one that regressed.
- One case, one policy, and a failure we caused ourselves by changing the camera's colour.
- The case was accepted under the older rule of ADR 0015, and we played the team's part.
