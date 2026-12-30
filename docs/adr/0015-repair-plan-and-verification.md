# ADR 0015: A repair plan fixed before training, and paired verification

- **Status:** Accepted; the verdict and the states are replaced by [ADR 0017](0017-report-and-accept.md), and
  the backends by [ADR 0018](0018-demonstrations.md)
- **Date:** 2026-12-24

## Context

Stage 6 turns a confirmed failure into a checkpoint that no longer fails, and must show that the claim
is true. The usual ways to fool oneself are testing on what was trained on, choosing the test after
seeing results, comparing runs that differ in more than the checkpoint, and not noticing that the
policy got worse elsewhere.

## Decision

**The plan comes first.** `faultline repair plan` writes a `RepairPlan`: the promoted capsules to fix, the
ranges of each perturbation that repair data may use, the held-out conditions, the number of episodes,
and the decision rule. Its content hash is its ID, and the training data and the report both carry it.
The plan is refused if a capsule lies outside the training ranges, or a held-out condition inside them.

**Groups.** `faultline verify` runs four kinds of episodes, each with the old and the new checkpoint:

| Group | Scene | Question |
| --- | --- | --- |
| `capsule` | The capsule's own seed and perturbation, fresh noise | Is this failure fixed? |
| `region` | The capsule's perturbation, other scenes | Is it fixed beyond that one scene? |
| `held_out` | A perturbation outside the training ranges | Does the fix generalize? |
| `clean` | No perturbation | Did anything get worse? |

**Pairs.** Both checkpoints get the same seed, scene, and noise seed, so only the checkpoint differs. The
exact McNemar test looks at the pairs in which one failed and the other did not. Holm's correction
applies to the `capsule`, `region`, and `held_out` groups together. Any failure counts, not only the
original mode: trading one failure for another is not a repair.

**Verdict.**

- **verified:** every capsule group improved significantly, and clean episodes did not get worse: no
  significant loss, and an observed loss of at most 10 points.
- **regressed:** a capsule group or the clean group is significantly worse.
- **not shown:** anything else.

`region` and `held_out` are always reported and never decide the verdict. A repair that works only on its
own scene is therefore visible, not hidden.

**States.** A verified repair moves its capsules `promoted` -> `repaired` -> `verified`. Any other verdict ends in
`regressed`, which here means that the new checkpoint failed verification.

**Backends.** A `RepairBackend` prepares data and trains. It writes a `RepairLineage` with the plan ID, the
source data and its revision, the share of unchanged examples, and the training settings. FaultLine
verifies a checkpoint the same way if a team trained it some other way.

**Two checkpoints of one stack.** Stacks already read `FAULTLINE_POLICY_CHECKPOINT`. `verify` loads the stack
once per checkpoint. A local checkpoint's identity includes a hash of its weights.

## Alternatives considered

- **Two independent samples (Fisher):** needs more episodes, because scenes differ in difficulty.
- **Proving that clean performance is unchanged:** needs several hundred episodes for a 10-point margin.
  The report gives an interval for the change instead of claiming equality.
- **Requiring held-out improvement:** a team may want a narrow fix. Reporting it is enough.

## Consequences

- "No regression" means none was detected. The interval says how large one could still be.
- Episodes are spent evenly over the groups. Forty pairs find a change from 100% to 70% failures, but
  not from 60% to 50%.
