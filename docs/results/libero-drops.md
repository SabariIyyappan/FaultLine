# Dropped objects on LIBERO: results

**FaultLine captured and exactly replayed dropped objects on two tasks, but confirmed none of them.** All
three validated drops are flaky. One of the six drops checked in this experiment was a false alarm.
The rules and sample sizes were committed first, in the [protocol](libero-drops-protocol.md). Task 7
has a verdict only through a follow-up, registered after the main run captured no drop there.

- **Stack:** `libero-smolvla`, suite `libero_10`, tasks 1 and 7
- **Date:** 2026-12-24 and 25 · **Hardware:** Apple M5 Mac, model on `mps` · **Code:** commit `780634e`
- **Raw results:** [`libero-drops/`](libero-drops)

## Clean episodes and captures

| | Task 1 | Task 7 |
| --- | --- | --- |
| Clean episodes that failed | 5 of 40 | 12 of 40 |
| Clean episodes flagged as a drop | 1 of 40 | 2 of 40 |
| Condition for the capture | camera moved 10 cm in x and y | none |
| Captured failures | 18 of 30 | 9 of 30 |
| Captured drops | 2 | 0 |

## Verdicts

| Capsule | Task | Replays (actions, captured noise) | Dropped again | Needed above | Verdict |
| --- | --- | --- | --- | --- | --- |
| `5d9c552f4296` | 1 | exact, exact | 7 of 40 (18%) | 13% | Flaky |
| `31cb159c9f99` | 1 | exact, exact | 6 of 40 (15%) | 13% | Flaky |
| `0010028418ac` (follow-up) | 7 | exact, exact | 10 of 40 (25%) | 17% | Flaky |

All three recurred more often than in clean episodes, but not clearly above the bar. That does not
establish that these scenes cause drops.

## Were the drops real?

Finger contacts and camera frames were checked for the two captured drops, the pilot's drop, and the
three drops in the clean episodes, which were run again with the same seeds.

| Drop | What happened | Real drop? |
| --- | --- | --- |
| Task 1, `31cb159c9f99` | The cream cheese slips out of the grip and falls | Yes |
| Task 1, `5d9c552f4296` | The gripper hooks and lifts the basket, which slides off | A slip, but not of an object to be picked up |
| Task 7, `0010028418ac` | The can is lifted 6 cm, slips, and lands on the table | Yes |
| Task 1, clean episode 26 | The cream cheese falls from about 20 cm | Yes |
| Task 7, clean episode 34 | The can falls from about 17 cm onto the table | Yes |
| Task 7, clean episode 19 | The can lands inside the basket | **No** |

The detector was not changed after these results. Its limit on how far the fingers may open came from
five earlier cases, and here it missed one release. Without the false alarm, task 7's clean rate would
be 1 of 40 instead of 2.

## What this shows

- **Exact replay and recurrence are different things.** Each drop replays exactly, yet with fresh noise
  it returns in at most a quarter of the attempts. For this policy, drops depend heavily on chance.
- **Comparing the actual failure matters.** Judged only by how the episode ended, any timeout would have
  counted as the drop coming back.

## Limits

- Three capsules, one policy, two tasks. The six checked drops are too few to estimate how often the
  detector is wrong, and episodes it did not flag were not searched for missed drops.
- The recorded reruns were judged by the detector alone, so they may contain false alarms too.
- The pilot chose the tasks because drops occurred there.
- Baselines store no recordings, so their failures can be checked only by running them again.
