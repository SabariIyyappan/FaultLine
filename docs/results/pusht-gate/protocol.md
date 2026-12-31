# Gating PushT checkpoints on a fixed failure: protocol

Committed before the runs it describes. Rules: [ADR 0016](../../adr/0016-gate.md) and
[ADR 0017](../../adr/0017-report-and-accept.md).

- **Question:** on a real policy, does `faultline gate` block the checkpoint that has the failure and let
  the repaired one through, and how long does it take?
- **Case:** `lost-red`, from the [second PushT repair](../pusht-repair-2.md). It became `verified` under the rule
  of ADR 0015, before `faultline accept` existed. No team accepted it; we play that part here.
- **Stack:** `pusht` on an Apple M5 Mac, model on `mps`. **Code:** `main` at `ddd9c75`.

## Runs

| Gate | Candidate | Expected |
| --- | --- | --- |
| 1 | `lerobot/diffusion_pusht` at `046fc28`, the original | blocked, because `lost-red` is back |
| 2 | The checkpoint of the second repair | passed |

Both use the default rule, without `--clean-limit`: the case decides, and 40 clean pairs against the original
are only reported. The gates run one after the other on the same store. Each case is rerun up to 40 times
with noise that neither the validation nor the verification used.

The bar is 55%, halfway between the two failure rates of the verification. If the true rates are the
ones measured there, the exact chances are:

| Candidate | Blocked | Passed | Cannot tell |
| --- | --- | --- | --- |
| Original, 82% | 87% | under 0.1% | 13% |
| Repaired, 28% | under 0.1% | 90% | 10% |

## Reporting

- **Success** is exactly the two expected answers. Any other answer is published as it is, and nothing
  is rerun with other settings to change it. "Cannot tell" counts as a miss.
- The time of each gate, and how much of it went to the case and to clean episodes.
- **Limits known now:** the repaired checkpoint also set the bar, so gate 2 tests for false blocks, not
  for how the gate treats a later, independent checkpoint. Gate 1 is the checkpoint the failure was
  found on, not a new one that regressed.

## Amendment, 2026-12-27, after a first run that tested nothing

Both gates ran on 2026-12-26 and answered "cannot tell" without rerunning the case once: `faultline gate` refused
the saved verification, because ADR 0017 had added fields to the report's format and the store compared
the record's ID with the new format. That is a bug in FaultLine, not an answer about the checkpoints.

- **Changed:** only the code, to the commit that fixes the loading of older records.
- **Unchanged:** the case, the rule, the noise, the expected answers, and the reporting.
- **Known from the first run:** the clean episodes, 14 of 40 failed for the original and 11 of 40 for the
  repaired checkpoint. They are reported only, and the second run reuses them. The case has no results yet.
- The write-up reports the first run too.
