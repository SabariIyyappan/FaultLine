# ADR 0017: Verification reports, and the team decides

- **Status:** Accepted
- **Date:** 2026-12-26
- **Changes:** the verdict and the states of [ADR 0015](0015-repair-plan-and-verification.md), and the clean
  episodes of [ADR 0016](0016-gate.md)

## Context

FaultLine captures a failure, reproduces it, and prepares training data. How to train is the team's
choice, and so is whether the new checkpoint is good enough: that depends on their robot and task.

`faultline verify` took that decision for them. Its rule accepted an observed loss of up to 10 points on
40 clean episodes and ignored chance: with the disagreement seen on PushT, a checkpoint that is
15 points worse passed 36% of the time. A stricter rule needs several hundred episodes for a policy that
often fails, and still has to choose a limit that only the team can justify.

## Decision

**`verify` reports, without a verdict.** For each group it gives both failure counts, the change with its
95% interval, whether the difference is statistically clear, and which episodes were fixed or newly
broken. It exits with 0 when the comparison ran.

**The team accepts a fix.** `faultline accept <case>` records that decision, with the report it rests on and an
optional note. It refuses a case that did not fail less often with the new checkpoint, and warns if the
improvement is not statistically clear.

**States.** `verify` moves its capsules to `repaired`: a new checkpoint exists and was compared. `accept` moves
them to `verified`. A repaired capsule can be compared again, with this or another checkpoint.

**`gate` guards accepted fixes.** Its test for a returned failure does not change, because CI needs an answer.
Clean episodes are reported and do not decide, unless the team sets `--clean-limit`:

- **passed:** the whole 95% interval of the loss is within the limit;
- **blocked:** the loss is significant and larger than the limit;
- **cannot tell:** anything else. More `--clean-episodes` narrow the interval.

## Alternatives considered

- **Better, worse, or not enough evidence, with sequential testing:** sound, and close to
  [STEP](https://arxiv.org/abs/2503.10966). It still decides for the team, and costs hours on slow stacks.
- **Counts without intervals:** 17 against 23 of 40 looks like a loss, but may be chance.
- **No decision in `gate` either:** a check in CI that never fails guards nothing.

## Consequences

- `verify` alone no longer fails a CI job. `gate` does.
- Old plans and verification reports still load. `clean_margin` in a plan and `verdict` in a report are kept for them and
  are no longer used.
- Success or failure is all that is compared. A score for partial progress would need fewer episodes; it
  needs a place in the environment contract and is left for later.
