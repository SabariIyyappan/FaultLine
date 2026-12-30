# ADR 0018: The team writes its demonstrations, FaultLine chooses the copies

- **Status:** Accepted
- **Date:** 2026-12-30
- **Changes:** the backends of [ADR 0015](0015-repair-plan-and-verification.md)

## Context

FaultLine prepares training data, and the team trains. So far a stack had to do all of the preparing in
`RepairBackend.prepare`: draw values within the plan, keep the share of originals, write the dataset, and
record its origin. Only PushT did. Every other team would have had to write the same logic again.

Only one part really differs between teams: how a demonstration is stored, and how it is made to look
like the failure.

## Decision

**A stack supplies `Demonstrations`:** a source, a revision, `count()`, and `write(copies, out_dir)`. Each
`DemoCopy` names a demonstration and the changes to apply, such as `{"light": 0.4}`. No changes means the
original. How to apply them is the team's choice: edit images, render again in a simulator, or call an
existing pipeline.

**FaultLine chooses the copies.** `faultline repair prepare` keeps every original, adds changed copies until
the plan's share is reached, draws each value evenly from the plan's ranges, checks it against the plan,
and writes `lineage.json`. The plan's ID seeds the draw, so one plan always gives the same copies.

**The team chooses the ranges**, with `repair plan --train`, as before. A plan that does not cover the
failure is still refused.

**`RepairBackend` only trains**, and stays optional.

## Alternatives considered

- **A built-in image editor for LeRobot datasets, and a re-renderer for simulators:** no code for teams that
  fit, but it ties FaultLine to certain formats and simulators.
- **Suggesting a range from the failure:** any rule would be a guess. The team knows its robot.

## Consequences

- The failure must be caused by a setting that the stack declares in its perturbation space.
- The recorded actions must stay correct under the change. That holds for camera, colour, and light, but
  not when objects move. FaultLine cannot check this.
- A stack that implemented `RepairBackend.prepare` must move that code to `Demonstrations.write`.
