# Gating PushT checkpoints on a fixed failure: protocol

Committed before the runs it describes. Rule: [ADR 0016](../adr/0016-gate.md).

- **Question:** on a real policy, does `faultline gate` block the checkpoint that has the failure and let
  the repaired one through, and how long does it take?
- **Needs:** the `lost-red` case, verified by the [PushT repair](pusht-repair-protocol.md). If that repair, or
  its one second attempt, is not verified, this experiment does not run.
- **Stack:** `pusht` on an Apple M5 Mac, model on `mps`.

## Runs

| Gate | Candidate | Expected |
| --- | --- | --- |
| 1 | `lerobot/diffusion_pusht` at `046fc28`, the original | blocked, because `lost-red` is back |
| 2 | The repaired checkpoint | passed |

Both use the default rule, 40 clean pairs, and the original as the reference. They run one after the
other on the same store, so gate 2 reuses the reference's clean episodes where the gate allows it.

## Reporting

- **Success** is exactly the two expected answers. Any other answer is published as it is.
- "Cannot tell" for gate 2 is a real possibility: the policy fails 52% of clean episodes, and ADR 0016
  gives an unchanged checkpoint about a 63% chance to pass when a repair ends at that rate. It would
  count as a miss, and nothing is rerun with other settings to change it.
- The time of each gate, and how much of it went to the case and to clean episodes.
- **Limits known now:** the repaired checkpoint also set the bar, so gate 2 tests for false blocks, not
  for how the gate treats a later, independent checkpoint. Gate 1 is the checkpoint the failure was
  found on, not a new one that regressed.
