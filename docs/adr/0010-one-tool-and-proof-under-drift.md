# ADR 0010: One tool, and proof under drift first

- **Status:** Accepted
- **Date:** 2026-12-21
- **Outcome (2026-12-23):** the drift bench passed both criteria; see
  [the results](../results/drift-bench.md).

## Context

Capsules reproduced every evaluated failure on three stacks, where saved seeds often did not. But the
only thing the seeds missed was the policy's noise, on deterministic simulators where nothing changed.
A careful team that keeps the seed, noise seed and actions gets the same result.

We compared six open-source projects on 2026-12-20 (plan section 23). Inspect Robots and AllenAI's
vla-evaluation-harness run and record evaluations well. Provael, robogate, policy-diff and Rollout
Doctor cover red-teaming, release gates, paired statistics and run diagnostics; they are early, solo
projects. None of them re-executes a failure from recorded state, checks that a restore really
works, or locates where a rerun first diverged.

The plan said to integrate these tools. A team would then need several projects to work through one
failure.

## Decision

1. **FaultLine is one tool for the problem space**, from the evaluation run to the release gate. It
   does not call or depend on other robot-evaluation projects. It takes in their functionality,
   reimplemented from documented behavior by default, or copied where that is better, and credits
   them:
   - copied code keeps its copyright and license header and is listed in `THIRD_PARTY_NOTICES.md` with
     its source repository, commit, license, and changes;
   - reimplemented ideas are credited in `docs/acknowledgements.md` and in the implementing module's
     docstring.

   Libraries that are not evaluation tools, such as LeRobot, simulators and PyTorch, stay ordinary
   dependencies of adapters, never of the core. FaultLine does not fork a robot-learning framework.

2. **The next stage is a do-or-die test**, the drift bench
   ([protocol](../results/drift-bench-protocol.md)). It compares FaultLine with a careful team after
   a change of hardware, library version, model timing, or physics, and with ten planted bugs.
   - Pass: continue the roadmap.
   - Shrink: only one criterion holds. Keep that part as a small library.
   - Stop: neither holds. Stop the reproduction pitch.

   Validation and minimization, repair, regression gating and discovery wait for a pass. The result
   is published either way.

## Alternatives considered

- **Integrate the other tools:** smaller scope, but a team needs several projects and data formats
  for one failure, and FaultLine's value would depend on others' roadmaps.
- **Fork the other tools wholesale:** fastest to a feature list, but FaultLine would maintain code it
  does not understand, most of it outside the problem it is judged on.
- **Build repair next, as planned:** the full story sooner, but on a base that has not been shown to
  beat what a careful team already does.

## Consequences

- Plan sections 1, 3, 9, 17, 22, 23 and 26, the README and `CONTRIBUTING.md` change to match.
- FaultLine's scope grows: run linting, comparison statistics and a release gate become its own
  features. Each is added only after the drift bench passes, and only as far as it serves a failure.
- Code copied from MIT, BSD-3-Clause, and Apache-2.0 projects is compatible with FaultLine's
  Apache-2.0 license, provided the notices are kept exactly.
- If the bench says stop, this decision is revisited before any of the new scope is built.
