# Drift bench: results

**Verdict: pass.** By the rules fixed in advance in the [protocol](drift-bench-protocol.md), both
criteria hold. The margin on the first is narrow, and it depends on counting explained failures as
well as reproduced ones. Both points are covered below.

- **Dates:** 2026-12-21 to 2026-12-23
- **Stacks:** Diffusion Policy on PushT; SmolVLA on LIBERO (`libero_10`, task 4); a PPO policy on
  ManiSkill3 `PushCube-v1`
- **Hardware:** Apple M5 Mac (`mps` and CPU); Google Colab with an NVIDIA T4
- **Raw results and the analysis script:** [`drift-bench/`](drift-bench/). Run
  `python docs/results/drift-bench/analyze.py` to regenerate every number here.

## The question

A robot policy fails. Later, an engineer tries to bring that failure back to debug it, but by then
something has **drifted**: the model runs on other hardware, a library version moved, the model server
answers with different timing, or the physics runs on a GPU and doesn't repeat itself exactly. A
drifted rerun need not fail the same way, and it shouldn't be forced to. What the engineer needs
from each failure is a reliable answer:

1. **Reproduced:** with the same inputs, the failure still happens on the new setup; or
2. **Explained:** it doesn't, and the tool shows where the rerun first went differently, confirmed by
   putting the original value back and seeing the failure return.

A failure that gets either answer counts as **recovered**.

## What FaultLine was compared with

The comparison is with the **hand-built setup**, arm D in the protocol, where it is called the
"careful team". It is what a well-run team builds around its model without FaultLine. It saves the
environment seed, the model's noise seed, and every observation and action. To debug, it reruns from
the seeds and diffs the logs step by step. We wrote it ourselves, as a strong version of common
practice. FaultLine is meant to replace building it, so the test asks whether a team gives anything up
by using FaultLine instead, and what it gains when the setup drifts.

FaultLine (arm E) reruns from a capsule. It restores the saved simulator state, gives the model the
noise it actually drew, and, for async models, repeats when each chunk arrived. The model and the
physics are then computed again on the new setup. Only the drifted part differs from the original.

## Results

Each cell gives the number of failures, out of 12, that were reproduced, explained or left
unexplained.

### Conditions in the verdict

| Condition | What changed | FaultLine | Hand-built |
| --- | --- | --- | --- |
| 2a, PushT | Model from Mac GPU to Mac CPU | 9 · 3 · 0 | 4 · 2 · 6 |
| 2b, PushT | Model from Mac GPU to NVIDIA GPU | 11 · 1 · 0 | 6 · 0 · 6 |
| 2b, LIBERO | Model from Mac GPU to NVIDIA GPU | 10 · 2 · 0 | 10 · 0 · 2 |
| 3, PushT | PyTorch 2.15.0 → 2.14.1 | 10 · 2 · 0 | 10 · 2 · 0 |
| 3, LIBERO | MuJoCo 3.3.7 → 3.2.7 | 11 · 0 · 1 | 11 · 0 · 1 |
| 5, ManiSkill | Physics on the GPU, 16 scenes at once (same setup) | 11 · 1 · 0 | 9 · 0 · 3 |
| **Total** | | **62 · 9 · 1** | **50 · 4 · 18** |

**Criterion 1:** FaultLine recovered 71 of 72 (99%; 95% interval 93–100%), the hand-built setup 54 of
72 (75%; 64–84%). The gap is **+23.6 points**, against at least +20 needed. Paired by failure,
FaultLine recovered 17 that the hand-built setup did not, and the reverse never happened (exact
McNemar p ≈ 0.00002).

### Controls and conditions reported separately

| Condition | What changed | FaultLine | Hand-built |
| --- | --- | --- | --- |
| 1, PushT, Mac | Nothing | 12 · 0 · 0 | 12 · 0 · 0 |
| 1, PushT, Colab | Nothing | 12 · 0 · 0 | 12 · 0 · 0 |
| 1, LIBERO, Colab | Nothing | 12 · 0 · 0 | 12 · 0 · 0 |
| 4, PushT | Async model: each chunk arrives 1–3 steps late, at random | 12 · 0 · 0 | 7 · 0 · 5 |
| 5b, ManiSkill | GPU physics, failure simulated alone instead of with 15 others | 7 · 5 · 0 | 8 · 0 · 4 |
| 5c, ManiSkill | Physics moved from GPU to CPU | 7 · 4 · 1 | 7 · 3 · 2 |

With nothing changed, both reproduced every failure. On PushT, a rerun from the seed alone with
fresh noise reproduced only 15 of 36 tries, about the rate at which this policy fails anyway.

### Planted bugs (criterion 2)

Each bug was planted between capture and rerun, on 3 failures, with the right answer known in
advance. A bug counts as named when the answer is right for at least 2 of the 3.

| Bug | Stack | Correct layer | FaultLine | Plain diff of logs |
| --- | --- | --- | --- | --- |
| State normalization slightly wrong | PushT | Model input | ✅ | ❌ (executed action) |
| Camera image flipped | PushT | Model input | ✅ | ❌ (executed action) |
| Rendered at another resolution | PushT | Observation | ✅ | ✅ |
| Observation one step stale | PushT | Observation | ✅ | ✅ |
| Noise generator not seeded as asked | PushT | Model noise | ✅ | ❌ (executed action) |
| Inference in bfloat16 | PushT | Predicted chunk | ✅ | ❌ (executed action) |
| Actions unnormalized wrongly | PushT | Predicted chunk | ✅ | ❌ (executed action) |
| Chunk executed a step late | PushT | Executed action | ✅ | ✅ |
| Controller gain 10% higher | PushT | Physics state | ✅ | ❌ (observation) |
| Soft reset instead of hard | LIBERO | Scene state | ❌ (no difference found) | ❌ (observation) |

**Criterion 2:** FaultLine named **9 of 10**, the plain diff **3 of 10**. FaultLine needed at least
8 and the diff at most 5.

## Why FaultLine recovered more

The hand-built setup saves instructions for recreating each input. FaultLine saves the inputs
themselves. On an unchanged setup, the two come to the same thing. Under drift, the instructions
produce different inputs, so the hand-built rerun changes two things at once: the drift, and its own
inputs. When its failure disappeared, it couldn't tell which one caused it. In this test it was
almost always its own inputs.

| What the rerun needs | Hand-built setup saves | FaultLine saves | Where it mattered |
| --- | --- | --- | --- |
| The model's noise | the seed | the noise actually drawn | Device changes (2a, 2b): the same seed draws different noise on a Mac GPU, a CPU and an NVIDIA GPU |
| Where everything starts | the seed (reset and hope) | the simulator state | GPU physics (5): a fresh reset landed slightly differently, and 3 failures were lost |
| When each chunk arrived | nothing | the arrival step of each chunk | Async (4): 5 failures lost |

To find causes, the plain diff reports the first logged value that differs. Most planted bugs
changed the model's internals before they changed anything the hand-built setup logs, so the first
difference it saw was usually "the actions differ". FaultLine compares each stage separately, in this
order: observation, model input, noise, model output, executed action, physics state. It then
confirms the cause by substitution.

**Where FaultLine had no advantage:** when the drift changed the computation itself (condition 3,
PyTorch or MuJoCo versions), both setups fed the same inputs through slightly different math and tied
exactly.

## How much the verdict depends on

- **Counting explanations.** The registered rule counts a failure as recovered if it was reproduced
  or explained. Counting reproductions alone, FaultLine has 62 of 72 and the hand-built setup 50 of
  72: a gap of **16.7 points**, below the 20 needed. On that reading the verdict would be **shrink**.
  We report the registered rule as the verdict, and this as its main sensitivity.
- **Device changes.** Of FaultLine's 17 paired wins, 14 come from moving the model to another device
  (conditions 2a and 2b), where a noise seed stops meaning the same numbers. A team that saved its
  noise tensors would close most of that gap. FaultLine does this for every stack, without the team
  building it.
- **How the hand-built setup's explanations were scored.** In the drift conditions, the correct cause
  isn't known in advance. The protocol uses FaultLine's confirmed cause as the reference answer and
  credits the hand-built diff when it names the same group. So FaultLine partly grades the other
  arm. The planted bugs don't have this problem, because their answers were fixed beforehand.

## What didn't work, and other limits

- **FaultLine hides reset bugs instead of reporting them.** With LIBERO's soft-reset bug, FaultLine
  restored the saved scene, which overwrote whatever the faulty reset did. The failure came back
  exactly and the diagnosis found nothing. FaultLine is unaffected by such a bug, but it can't tell a
  team that its reset is broken. A check that compares the environment's own reset with the saved
  starting state would catch this. It's added to the roadmap.
- **FaultLine's own restore isn't exact on GPU physics.** The adapter check, run on the T4, measured
  that GPU physics doesn't repeat itself: identical inputs gave a cube orientation that differed
  already at the first step, by about 2.5 millionths. It also found that ManiSkill's save-and-restore isn't
  exact there, so the adapter honestly reports `snapshot_restore` as not supported on the GPU. When a
  failure from 16 parallel scenes was simulated alone (5b), FaultLine reproduced only 7 of 12, one
  fewer than the hand-built setup. It explained the other 5. Its reproductions on the GPU (condition 5)
  were within tolerance, not bit-exact.
- **Reproduced means the same outcome, not the same trajectory.** After a device change, FaultLine's
  reruns on PushT already differed slightly at the first step, by about 0.00005 in the predicted
  actions, and still failed the same way. That is the intended meaning of reproduced under drift, but
  it isn't an exact replay.
- **Every failure was a timeout.** All 72 captured failures were "ran out of time", the easiest kind
  to reproduce by chance. On PushT, 15 of 36 reruns with fresh noise failed anyway. The paired design
  controls for this, since both arms get the same failures, but other kinds of failure, such as
  dropping an object or a collision, are untested.
- **The planted-bug result rests mostly on PushT.** Nine of the ten bugs ran there. LIBERO ran only
  the soft reset, after the runs were trimmed (protocol, 2026-12-21).
- **Small numbers.** 12 failures per condition and one task per stack. Within a single condition,
  only PushT's device changes reach p < 0.05. The verdict rests on the pooled result.
- **The hand-built setup is one reasonable version.** A team that also logs model inputs, noise
  tensors and chunk timing would do better. That team would be building most of what FaultLine
  provides.
- **No real outside team yet.** An AI agent connected PushT from the guide, and we connected
  ManiSkill. A real team connecting its own stack is still the open test of the "easy to adopt" claim.

## Not part of the verdict: work FaultLine saves

- **Connecting a stack:** the PushT and ManiSkill adapters are each about 400 lines, excluding
  comments and blank lines. With the guide and template, an AI agent connected PushT in about
  25 minutes ([PushT results](pusht-diffusion.md)).
- **Hidden mistakes the adapter check caught,** which a hand-built setup would have trusted:
  1. LIBERO: restoring MuJoCo's state missed robosuite's sensor and gripper state; the arm reading was
     about 0.7 mm off ([ADR 0006](../adr/0006-libero-restore-state.md)).
  2. PushT: pymunk's saved state read back correctly, then continued differently.
  3. ManiSkill on CPU: its state dictionary restored the cube's spin about 0.2% off.
  4. ManiSkill on GPU: physics not repeatable, and restore inexact (above).
  5. FaultLine itself: it compared recorded noise only when an adapter declared it. Found while
     building the bench, fixed before any run.

## Decision

Pass. Stage 4 of the roadmap is done, and stages 5 onward are unblocked. Changes the results call
for:

- Add a reset check that compares the environment's own reset with the saved starting state, so reset
  bugs are reported rather than masked.
- Report reproduced and explained separately everywhere FaultLine summarizes a rerun, as this
  write-up does.
- Test failures other than timeouts, and more than one task per stack, before stronger claims.

## Changes from the protocol

Every change is dated in the protocol and was made before the results it affects. In short:
- Arms A and B (seed only, and seed plus initial state) ran only in PushT condition 1.
- LIBERO's CPU condition was dropped as too slow.
- LIBERO's library change moved MuJoCo down a version, because hf-libero pins MuJoCo below 3.4.
- The remaining runs moved to Colab. Conditions 3 and 4 and the planted bugs use a second set of
  12 failures captured there, so each still changes one thing.
- ManiSkill's 5b and 5c were added, and are reported outside the verdict.

The LIBERO seed-only baseline the protocol mentions is in
[libero-smolvla-reproduction-seed0.md](libero-smolvla-reproduction-seed0.md).
