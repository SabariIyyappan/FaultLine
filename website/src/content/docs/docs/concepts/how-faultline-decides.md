---
title: How FaultLine decides
description: The rules behind confirmed failures, side-by-side comparisons, and the release gate.
---

A policy with random noise can fail or succeed in the same scene. So FaultLine repeats episodes and asks whether a
difference could be chance. You do not need this page to use FaultLine. It is here so that you can check the rules.

They all share three ideas:

- **The rule comes first.** It is fixed before the episodes run and saved with the result.
- **Trying again does not help.** The random numbers come from the capsule, so the same test gives the same episodes.
- **"Cannot tell" is an answer.** FaultLine does not turn weak evidence into a yes.

## Is a failure more than chance?

`validate` counts how often the same failure happens again, and compares it with a threshold: the normal rate of that
failure plus 10 points, or the upper end of the normal rate's likely range if that is higher.

It looks after 5, 10, 20, and 40 reruns, and stops when an exact binomial test is clear in either direction. The 5%
chance of a wrong answer is split over these four looks. If you validate several capsules together, a correction for
many tests (Benjamini-Hochberg) applies as well.

With a policy that already fails often, only strong effects are confirmed.
Details: [ADR 0012](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/adr/0012-validation-rule.md).

## Is the smaller condition enough?

`minimize` uses the same rule for each condition it tries. Because it tries many, it could be lucky once. The result is
therefore confirmed again with noise that the search did not use.
Details: [ADR 0014](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/adr/0014-minimize-and-promote.md).

## Is the new policy better?

`verify` runs both policies on the same episodes. Episodes in which both succeed or both fail say nothing about the
difference, so an exact McNemar test looks at the others. The report gives a 95% range for the change.

There is no verdict. In an earlier version, FaultLine accepted a loss of up to 10 points on 40 clean episodes. A policy
that was really 15 points worse could pass that by luck about a third of the time. How much loss is acceptable depends on
your robot, so [you decide](../../guides/compare-policies/#decide).
Details: [ADR 0017](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/adr/0017-report-and-accept.md).

## Is an old failure back?

`gate` has to answer, because CI needs a yes or no. For each fixed case it uses a bar halfway between the failure rate
before the fix and the one after it, and reruns the case 5, 10, 20, or 40 times:

- clearly above the bar: the failure is back, and the gate **blocks**;
- clearly below: still fixed;
- neither: **cannot tell**.

If no case is above its bar, the gate blocks by mistake at most 5% of the time. A fix that only helped a little often
ends in "cannot tell", because before and after are too close together.
Details: [ADR 0016](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/adr/0016-gate.md).
