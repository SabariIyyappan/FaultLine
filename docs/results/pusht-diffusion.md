# A second stack: Diffusion Policy on PushT

FaultLine's first real stack was SmolVLA on LIBERO, connected by the people who wrote the contracts.
This test asks two harder questions: do the contracts hold for a different kind of model and
simulator, and can someone connect a stack using only the public guide?

- **Stack:** `pusht`, policy `lerobot/diffusion_pusht` at `046fc28`, simulator `gym_pusht/PushT-v0`
- **Date:** 2026-12-20 · **Hardware:** Apple M5 Mac, 16 GB, model on `mps`, physics on the CPU
- **Versions:** LeRobot 0.7.1, gym-pusht 0.1.8, pymunk 6.11.1, PyTorch 2.15.0, diffusers 0.43.0
- **Raw results:** [`pusht-diffusion-reproduction-seed0.json`](pusht-diffusion-reproduction-seed0.json)

| | First stack | This stack |
| --- | --- | --- |
| Model | Flow matching, one noise tensor | Diffusion (DDPM), new noise at each of 100 steps |
| Physics | MuJoCo, with a full-state save function | pymunk, without a reliable one |
| Model input | Current observation | Last two observations |

## 1. Recording in an ordinary loop

The recorder was added to a plain LeRobot evaluation loop. Over 6 episodes it saved both failures,
kept none of the 4 successes, and had no recording errors. A capsule takes about 384 KB. `replay` and
`rerun` refuse these capsules and say that no simulator snapshot was recorded.

**Cost:** over 3 episodes, the time spent inside recorder calls was 0.17% of the run (0.34 s of 193 s),
including saving every episode. The recorded runs took 1.5% longer overall; three pairs are too few to
tell that apart from normal variation. On the toy stack, whose episodes last only 55 ms, the overhead
is about 21 ms per episode, or 37%.

## 2. The blind test

One fresh AI agent received the guide, the starter template, and public documentation. It was told not
to read FaultLine's other adapters, plan, or source. It worked in a folder that contained none of them.

- **It connected the stack in about 25 minutes, with no change to FaultLine's core**, and reported not
  opening FaultLine's source.
- All capabilities passed the adapter check. A captured 300-step failure replayed exactly and reran
  exactly with the policy acting again.
- The noise table and the advice about observation history worked on the first try.

### What it found

It logged about a dozen problems. The important ones:

| Problem | Change |
| --- | --- |
| **The adapter check accepted wrong restores** (see below) | Fixed in the core |
| The guide pointed to the engine's own save function first; that cost the most time | The guide now suggests repeating the actions first |
| The template's policy could not run on a new environment, so the environment could not be checked alone | `RandomPolicy` stand-in |
| The check passed although the robot never touched the block | New `probe_moves_scene` warning |
| A `/` in a snapshot name crashed the check | Reported as a failed check that names the allowed characters |
| `capture` printed nothing for minutes | One line per episode |
| Device, channel layers, and loose tolerances were not explained | Template comments and guide |

### The bug in the adapter check

The check restored a snapshot several times and compared those runs **with each other**, never with the
run that was not interrupted. A restore that is wrong in the same way every time therefore passed. With
pymunk's pickle, 45 of 45 restores were wrong, by up to 992 pixels, and the check still approved them.

It now compares with the uninterrupted run, and rejects that snapshot on all three seeds tried. The toy
stack, this stack, and the LIBERO environment (two tasks, random actions) pass the stricter check. This
is the one place where connecting the second stack led to a core change.

## 3. Saving the simulator state

| Approach | Restores that diverged |
| --- | --- |
| pymunk's pickle | 216 of 216 |
| Positions and velocities only | 170 of 216 |
| Pickle with the pose repaired | 228 of 288 |
| Pickle with internal body state copied | 225 of 288 |
| Seed and all actions, repeated | 0 of 288 |

The adapter uses the last one. It relies on the physics repeating exactly, so `restore` raises an error
if the state does not match. These counts come from the agent's experiments; a separate rerun of the
final adapter during review gave 0 of 180.

## 4. Reproducing failures

`faultline experiment reproduction --stack pusht --clean-episodes 15 --attempts 5 --max-capsules 5
--seed 0`, after the adapter check passed in the same store. It took about 80 minutes.

The policy failed 7 of 15 episodes (47%), all by running out of time. The first 5 failures were tested.

| | Reproduced | 95% interval |
| --- | --- | --- |
| Capsule, action replay | 5 of 5, exact | 0.57 to 1.00 |
| Capsule, policy rerun with captured noise | 5 of 5, exact | 0.57 to 1.00 |
| Seed only | 16 of 25 (64%) | 0.45 to 0.80 |
| Capsule with fresh noise | 16 of 25 (64%) | 0.45 to 0.80 |

Every capsule brought its failure back exactly, step for step. Rerunning from the seed alone brought
it back 64% of the time, not far above the 47% chance of any episode failing. Only 1 of the 5
failures (5 of 5 reruns) is reliably caused by its starting position; for the others, whether the
policy fails depends mostly on its noise.

### What did not work, or tells us little

- **The two rerun arms are identical here.** On PushT, an episode is fully decided by its seed and the
  policy's noise. There are no per-step perturbations or hidden scene state, so "seed only" and
  "capsule with fresh noise" are the same experiment. On LIBERO they differed. PushT cannot show the
  value of the scene snapshot; it shows the value of recording the policy's noise.
- **The sample is small.** Five failures and five attempts each give wide intervals. A run large
  enough to compare with LIBERO would take most of a day on this Mac.
- **Only one failure mode.** Every failure was a timeout; PushT has no other way to fail.
- **The guide was not tested on a stranger.** The agent stood in for an outside team. I wrote the guide
  knowing PushT's DDPM noise and observation history, so those sections may read more clearly for this
  stack than for another.

## Summary

- **Capability level:** level 2. Every capability was measured: restore, restageable start,
  deterministic physics, policy noise control, deterministic inference, and model input.
- **Problems found:** one bug in FaultLine's adapter check, and about a dozen in the guide, template,
  and messages. No change to the contracts was needed.
- **Recorder cost:** 0.17% of run time on this stack.
