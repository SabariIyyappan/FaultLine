# Drift bench: protocol

**Status:** fixed before any run. Committed 2026-12-21. Any later change to this file is listed under
"Changes after registration" with its reason, and the result reports both versions.

## Question

FaultLine reproduced every captured failure on three stacks, but only against rerunning a saved seed,
and only on deterministic simulators where nothing changed. Does FaultLine do better than a **careful
team** when something **has** changed between the failure and the rerun? That is when teams usually
lose failures.

The answer decides what FaultLine becomes (ADR 0010).

## Stacks and failures

- **PushT** with Diffusion Policy (`pusht`), on the Mac.
- **LIBERO** with SmolVLA (`libero-smolvla`, `libero_10` task 4), on the Mac. The CUDA condition runs on
  Colab.
- 12 failures per stack. These are the first 12 failures of a clean campaign started with seed 0,
  captured on the reference setup: Mac, `mps`, the pinned versions in each package. Every captured
  failure is used, including dull ones.

## Conditions

| # | Change between capture and rerun | Where |
| --- | --- | --- |
| 1 | None (control) | Mac |
| 2a | Policy on the CPU instead of `mps` | Mac |
| 2b | Policy on CUDA | Colab, T4 |
| 3 | One pinned dependency moves one minor version. PushT: torch. LIBERO: MuJoCo. The exact versions are recorded with the result | Mac |
| 4 | Async inference: the next chunk arrives after a measured, varying delay, as with a model server | Mac |
| 5 | GPU physics: ManiSkill3 on PhysX GPU. Time-boxed to one week of work; if it is not connected by then, reported as not done | Colab |

## Arms: what a team kept

| Arm | Kept | Can do |
| --- | --- | --- |
| A | Seed | Rerun with fresh noise |
| B | A + initial-state id | Rerun with fresh noise |
| C | B + policy noise seed | Rerun with the same noise seed |
| D: careful team | C + every observation and executed action, versions | C's rerun; replay the actions from the seed; a per-step diff of its logs |
| E: FaultLine | Capsule | Action replay; rerun with captured noise (and arrival schedule in condition 4); `faultline diagnose` |

Every closed-loop rerun starts at step 0 for every arm. Starting from a later snapshot would make
timeouts reproduce trivially.

Arm D's per-step diff is a short script published with the results. It names the first step where a
logged observation or executed action differs. If the observation differs first, it says
"environment"; if the action differs while observations match, "policy".

## Measures

For each failure, condition and arm:

1. **Closed-loop reproduction:** a rerun with the policy acting has the same outcome and failure
   mode. This is the primary measure, because testing a fix needs the policy acting. A and B get
   3 attempts and the rate is reported; C, D and E are deterministic and run once.
2. **Open-loop reproduction:** replaying the recorded actions gives the same outcome. Reported for D
   and E, not used in the pass rule. On CPU simulators it is expected to work for both.
3. **Explanation:** when a closed-loop rerun does not reproduce, does the arm name where the runs split?
   - Layers are grouped into **environment** (scene, robot and object state, rendered observation),
     **policy** (model input, noise, predicted chunk), and **execution** (executed action, next
     state).
   - FaultLine's explanation counts only if it is **confirmed by substitution**: putting the original
     value back brings the failure back. The confirmed layer's group is the reference answer.
   - D is credited when its diff names the same group. Failures with no confirmed layer are left out of
     explanation scoring for both arms.

A failure is **recovered** by an arm if it is reproduced closed-loop or explained.

Conditions 1 to 3 also run arms A to C. Conditions 4 and 5 run only D and E.

## Planted bugs

To test diagnosis where the answer is known, each bug is applied between capture and rerun to
3 failures per stack, on the reference setup. The list and the layer each one changes are fixed here:

| # | Bug | Layer |
| --- | --- | --- |
| 1 | Normalization statistics for the state input slightly wrong | Model input |
| 2 | Camera image flipped during preprocessing | Model input |
| 3 | Camera rendered at a different resolution, then resized back | Observation |
| 4 | Observation one step stale (sensor lag) | Observation |
| 5 | Soft reset instead of hard reset | Scene state at step 0 |
| 6 | Policy ignores the supplied noise and draws its own | Policy noise |
| 7 | Inference in bfloat16 instead of float32 | Predicted chunk |
| 8 | Action unnormalized with the wrong statistics | Predicted chunk |
| 9 | Chunk executed one step late | Executed action |
| 10 | Controller gain changed by 10% | Next state |

Bugs that cannot apply to a stack (for example, PushT has no hard reset) are marked as such and leave
that stack's denominator smaller. A bug counts as named correctly when the arm names its exact layer
in at least 2 of its 3 failures. D's diff can only name layers it logged.

## Pass rules

- **Criterion 1:** pooled over conditions 2a, 2b, 3 and 5 (those that ran), E recovers at least
  **20 percentage points** more failures than D.
- **Criterion 2:** FaultLine names the layer correctly for at least **8 of 10** planted bugs, and D's
  diff for at most 5.

| Result | Decision |
| --- | --- |
| Both hold | **Pass.** Continue the roadmap (plan section 17, stages 5 to 8) |
| Only one holds | **Shrink.** Keep the part that worked as a small library and offer it upstream |
| Neither holds | **Stop** the reproduction pitch |

Condition 1 is the control. Condition 4 is reported separately and is **not** in criterion 1: D does
not record when chunks arrived, so a gap there would show only that FaultLine records one more
field. It does test that FaultLine's async support works.

## What this can and cannot show

- Criterion 2 favors FaultLine by design, because it logs more layers than D. It tests whether
  FaultLine's diagnosis works on real stacks; until now it has never had a real divergence to
  diagnose. Criterion 1 is the real test.
- D is one reasonable careful team. A team that also logs model inputs, noise tensors and chunk
  timing would close part of the gap. Saying so is part of the result.
- Two stacks, one task each, 12 failures each. Intervals will be wide; they are reported with every
  rate.
- Mac and Colab runs come from different hardware by design. Within a condition, every arm uses the
  same failures, hardware and versions.

## Reporting

`docs/results/drift-bench.md` with raw JSON beside it, published whatever the result, with:
per-condition and per-arm rates with 95% Wilson intervals; paired E vs D comparisons with an exact
McNemar test; the planted-bug table; what did not work.

## Changes after registration

- **2026-12-21, before any run or capture (clarification).** "Noise seed" in arms C and D means
  seeding the policy library's own generator on the model's device, as a team does without
  FaultLine (`seed_native` in the adapters). Failures are therefore captured with that native
  seeding, using the episode seed, and the capsule records the noise actually drawn. For PushT's
  DDPM sampler that is the starting noise and the noise of each of its 100 steps. The same seed
  gives different noise on CPU and `mps`, which was checked before this entry.
- **2026-12-21, before any planted bug ran (how answers are read).** FaultLine's answer for a
  planted bug is the first diverging layer in its diagnosis (`first` in the report); the careful
  team's is the first logged quantity that differs: an observation names the observation layer, an
  executed action names the executed-action layer. For the soft-reset and controller-gain bugs,
  either state layer (scene state, or robot and object state) counts. Bug 6 is stated as "the
  policy's generator is not seeded as requested", the form in which teams meet it; a policy that
  only ignores supplied noise would look correct to a team that never supplies noise. Bugs 1 to 4
  and 6, 8, 9 are generic wrappers (`faultline/experiments/bugs.py`); 5, 7 and 10 come from each
  adapter. Also found while building the bench: FaultLine compared the recorded noise only when
  an adapter declared it as a channel. It now always compares it. This change is reported with
  the results.

- **2026-12-21, before any async capture (condition 4 delays).** Each chunk after the first arrives
  1 to 3 control steps after it was requested (100 to 300 ms at PushT's 10 Hz), drawn from the
  operating system's entropy, so no seed controls it, like network and GPU timing. On this Mac a PushT
  inference takes 2 to 3 s, longer than a whole chunk, so measured Mac latency would only show a
  robot that stalls. The range stands for a model server on a GPU instead. The robot keeps the whole
  predicted chunk queued and asks for the next one when half of `n_action_steps` is left, as
  LeRobot's async client does. Failures for this condition are captured separately, with async
  inference on. A and B draw fresh delays, and so does D, which did not record them. E repeats the
  recorded ones.
- **2026-12-21, during condition 2a, before any of its results (arms A and B dropped from 2a).** On
  this Mac's CPU, a PushT inference takes about 27 s, so condition 2a with all arms would take about
  30 hours. Arms A and B rerun with fresh noise from a generator that does not depend on the device, so
  moving the policy to the CPU tests nothing new for them; their condition 1 rates stand. Condition
  2a runs D and E only (`--attempts 0`). The first 2a run was stopped before it finished any failure.
- **2026-12-21, before any LIBERO condition 3 run (MuJoCo direction).** hf-libero 0.1.6 requires
  MuJoCo below 3.4, so LIBERO's condition 3 moves MuJoCo one minor version down, from 3.3.7 to
  3.2.7, rather than up. PushT's condition 3 moves torch from 2.15.0 to 2.14.1, also down. A team
  pinned by its benchmark meets exactly this: another machine or a colleague with an older pin.
- **2026-12-21, before any result of the runs it affects (runs trimmed to fit one night).** The full
  queue would have kept the Mac busy for one to two days. Cuts, none of which touch the pass rules:
  - Arms A and B run only in PushT's condition 1, which had finished 11 of 12 failures. Every other
    run uses D and E only (`--attempts 0`). The pass rules compare only D and E. LIBERO's seed-only
    baseline is the earlier reproduction experiment (`docs/results/libero-smolvla.md`). LIBERO's
    condition 1 was restarted without A and B; its 2 finished failures are kept apart, unreported.
  - LIBERO's condition 2a (CPU) is dropped. SmolVLA on this CPU is too slow, and condition 2b
    (CUDA) changes LIBERO's hardware.
  - Planted bugs: PushT runs every bug that applies to it, 3 failures each, as registered. LIBERO
    runs only soft reset, the one bug that cannot apply to PushT, on 3 failures. Criterion 2 is
    counted over the 10 bugs, each on a stack where it applies.
- **2026-12-22, before any of the runs it moves (remaining runs move to Colab).** The trimmed Mac
  queue in the previous entry never started. Running on the Mac was too slow, so every run left
  except condition 2a moves to a Colab GPU:
  - **2b (hardware):** the Mac-captured failures rerun on CUDA, as registered.
  - **New Colab reference set:** 12 failures per stack captured on Colab CUDA with the pinned
    versions, in the same way as the Mac set. Conditions 3 (PushT torch 2.14.1, LIBERO MuJoCo 3.2.7),
    4 (PushT async, its own capture) and the planted bugs run against this set, so each still changes
    one thing from where its failures were captured. Its own condition 1 (same setup on CUDA) runs too,
    as the control for that set.
  - PushT's policy now asks for deterministic CUDA kernels, as the LeRobot adapter already did.
  - Condition 2a (Mac CPU) finishes on the Mac with D and E, as already logged.
- **2026-12-22, before any ManiSkill capture or run (condition 5 defined).** The stack is ManiSkill3
  3.0.1 `PushCube-v1` with state observations and a PPO policy trained for this bench on CPU physics
  (`faultline_maniskill.train`, checkpoint in the package). The policy's sampling noise is its
  stochastic input, one vector per step. The policy was kept at about 60% success so that it fails.
  - **Reference:** Colab GPU, PhysX on the GPU (`physx_cuda`), 16 scenes simulated together; the
    recorded episode is scene 0, and the other scenes get the same commands. 12 failures, captured
    with native noise as on the other stacks. `faultline adapter check` runs first on that GPU and
    its report is published.
  - **Condition 5 (in criterion 1, as registered):** rerun on the same GPU with the same 16 scenes.
  - **5b and 5c (reported separately, not in criterion 1, because they are added now):** 5b reruns
    with the episode simulated alone (1 scene), as a team does when it debugs one failure from a
    parallel evaluation. 5c reruns on CPU physics.
  - Arms D and E only, as for the other conditions after the trim.
  - On CPU physics, restoring ManiSkill's own state dictionary changed the cube's spin by about 0.2%
    on the next step, so the adapter restores by repeating the commands from the seed and falls back
    to the state dictionary when the physics does not repeat. Found while building, before any run.
