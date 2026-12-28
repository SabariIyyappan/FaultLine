# ADR 0014: Minimize a confirmed failure, and promote it

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

A confirmed failure often comes from a scene with several perturbations, of which only some matter.
Repair and regression tests should use the smallest condition that still fails. The lifecycle also
requires promotion before repair, so a basic `promote` is needed now instead of in stage 7.

## Decision

**Search.** `faultline minimize` starts from a confirmed capsule and changes only its perturbation
point. Seed and initial state stay the same.

1. *Remove:* return one axis at a time to nominal. Keep the change if the failure survives. Repeat
   until no single axis can be removed.
2. *Shrink:* for each remaining numeric axis, search by halving between nominal and the smallest value
   that still fails, three times by default. Choices that are not numbers are only removed or kept.

**Survives** means that the validation rule (ADR 0012) returns `validated` for the smaller condition: the
same oracle, baseline, and threshold, with fresh noise. Anything else keeps the axis as it was.

**Error control is the last step, not the search.** The search makes many tests, so it can accept a
change by luck. Its result is therefore recorded as a new capsule, linked to the original by
`parent_id`, and validated again with noise the search did not use. Only if that confirms the child does
the original move to `minimized`. Otherwise it stays `confirmed` and the report says why.

**Budget.** A search uses at most 200 reruns by default, not counting the final validation. A test is
started only if it can be finished. When the budget ends, the smallest condition so far is used and the
report says that the search was cut short.

**Promote.** `faultline promote <capsule> --name <name>` turns a confirmed capsule into a named
regression case. A name in use by another capsule is refused, not moved. `faultline retire <capsule>
--reason <text>` ends its use. If a capsule has a confirmed smaller child, `promote` names the child and
asks for it instead.

## Alternatives considered

- **Delta debugging over sets of axes:** saves tests with many axes. The spaces here have four or five.
- **Splitting the 5% error over the search:** makes every test need many more reruns, to protect a
  result that is validated independently anyway.
- **Starting from the saved snapshot:** a snapshot of one scene need not fit another. The search resets
  with the capsule's seed and initial state, so both must be recorded.

## Consequences

- The result is "this smaller condition still fails", not an exact boundary: near the boundary the
  outcome is random, and the search keeps the larger value.
- Conditions that fail without any perturbation are reported as such: the starting scene is enough.
