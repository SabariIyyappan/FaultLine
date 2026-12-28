# ADR 0011: Check the environment's own reset, and separate explained from reproduced

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

The drift bench found that FaultLine hides reset bugs. A rerun restores the saved scene, which
overwrites whatever a faulty reset did, so the failure comes back exactly and the diagnosis finds
nothing. The bench also counted reproduced and explained failures together, which hid how much of the
result rests on explanations.

We measured how LIBERO's soft-reset bug behaves before choosing a check. On a newly built scene, the
faulty reset still gives the capsule's starting state bit for bit. Only a reset that follows some
robot motion differs (up to 0.04 in the physics state, plus gripper and images). With the bug
absent, all of these resets were identical on LIBERO and PushT.

## Decision

**Two comparisons, reported separately.** The check rebuilds the scene from the capsule's recipe,
resets with its seed and initial state, and compares:

- **after use:** a reset on a new scene with a reset after the capsule's first recorded actions. A
  difference means state from one episode reaches the next.
- **saved start:** a reset on a new scene with the capsule's saved snapshot. A difference means the
  reset no longer produces that start. If the environment's identity also changed since capture, the
  report names what changed and does not call it a problem. On LIBERO, moving from MuJoCo 3.3.7
  to 3.2.7 shifts the start by about `5e-9` on every capsule, with a sound reset.

**Tolerances are measured.** Two resets on newly built scenes give the normal variation of each
quantity. A difference counts only above ten times that, and above `1e-9`. Resets after use never set
the tolerance, because a bug there would hide itself.

**What cannot be compared is `not_checked`, with a reason,** never a pass: no seed, no snapshot, a
recording that starts partway through the episode, or a snapshot with other contents or shapes.

**Contract changes.** `DivergenceReport` gains two optional fields:

- `reset`, a `ResetCheck` holding both comparisons. It is not a divergence candidate: the rerun did
  not use the environment's reset, so the reset cannot be the cause of anything the rerun did.
- `verdict`: `reproduced`, `explained` (another outcome, with a cause confirmed by substitution), or
  `unexplained`.

Both are additions to schema 0.2.0, which has not been released. Older reports load with `null`.

**Where it runs.** `faultline diff` runs it by default (`--no-reset-check` skips it). `diagnose()` runs
it only when asked, so the drift bench's procedure is unchanged. `faultline adapter check` gains
`reset_after_use`, which counts toward `env.restageable_initial_condition`.

**Adapter contract.** `build()` must work after `close()`. That is the only way the core can ask for a
new scene, because adapters may reuse one when the recipe is unchanged.

## Alternatives considered

- **Only comparing with the saved start:** misses the bug this check exists for.
- **Reporting a reset fault as the first divergence:** would claim a cause for a rerun that never used
  the reset.
- **Comparing the starting observation with the saved one:** a changed camera or renderer would be
  reported as a reset bug. The normal diagnosis already reports those.

## Consequences

- `faultline diff` takes longer by a few scene builds and up to 50 steps.
- An adapter whose reset leaks state loses `env.restageable_initial_condition`.
- A leak that needs more than 50 steps, or an event the recorded actions do not cause, is not found.
