# ADR 0012: When a failure counts as confirmed

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

One failed rollout is only a candidate. Policies fail some clean episodes by chance, so a failure is
worth fixing or guarding against only if its condition fails more often than normal. Plan section 4.5
asks for a rule that is declared before the runs, stops early without inflating errors, and handles
many candidates. This ADR was written before any capsule was validated.

## Decision

**What is counted.** The policy reruns from the capsule's saved start with fresh noise. An attempt is a
hit if it fails in the capsule's failure mode. The reference is how often that same mode occurs in
clean episodes, so like is compared with like.

**Baseline.** `faultline baseline` runs clean episodes and stores a `Baseline`. It applies to a capsule
only if the stack, policy, environment, and step budget match. Its seeds start at 1,000,000, apart
from the seeds normally used for capture.

**Threshold.** The baseline rate plus 10 points, or the upper end of the baseline's 95% Wilson interval
if that is higher. A small baseline therefore raises the bar instead of hiding its uncertainty.

**Decision.** After 5, 10, 20, and 40 attempts, two one-sided exact binomial tests compare the hits with
the threshold, each at 5% divided by the four looks:

- significantly above: **validated**;
- significantly below: **rejected**;
- neither after 40 attempts: **flaky**.

**Exact tests, not Wilson intervals.** The plan named Wilson as the default. We computed the exact chance
of a false confirmation for true rates from 1% to 99%, with the same looks and the same split of the
error. Deciding by Wilson bounds reaches 14.5%, because the interval is approximate at 5 attempts. The
exact test never exceeds 2.9%. Wilson intervals remain for display.

**Many candidates.** When several capsules are validated together, their p-values (the smallest over
the looks, times the number of looks) go through Benjamini-Hochberg at 5%. A capsule that passes
alone but not together is flaky.

**Repeating does not help.** Noise seeds come from the capsule ID, so running the same validation
again gives the same attempts. A verdict cannot be improved by trying again.

**Every verdict is final** (added after the first real run). A flaky capsule could be validated again
alone, which kept its attempts but dropped the correction for many. `faultline validate` now accepts
only candidates. The [first run's](../results/pusht-validation.md) verdicts were not affected.

**Deterministic stacks.** If the policy draws no noise and both inference and physics repeat, further
reruns carry no information. One rerun decides, and the report says so instead of giving a rate.

**States.** `validated` moves on to `confirmed` with the reproduction level recorded, as the lifecycle
defines. Each transition stores the ID of its `ValidationReport`.

**Not accepted:** capsules whose recording starts partway through an episode. They start closer to
the failure than a clean episode does, so their rate cannot be compared with the baseline.

## Alternatives considered

- **Comparing with the overall clean failure rate:** a rare failure mode would be rejected because
  another mode is common.
- **A sequential probability ratio test:** fewer attempts on average, but it needs an assumed failure
  rate for a "real" failure, which we do not know.
- **SciPy:** the exact tail is a few lines, and the core stays light.

## Consequences

- With a high baseline the test is strict. At a threshold of 60%, a condition that fails 80% of the
  time is validated in 62% of cases, and one that fails 90% of the time in 99%.
- `rejected` means "not worse than normal", not "did not happen".
- The rule's settings are stored in every report, so results under other settings can be told apart.
