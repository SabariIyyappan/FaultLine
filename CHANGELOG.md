# Changelog

All notable changes to FaultLine are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow the policy in
[ADR 0004](docs/adr/0004-license-and-versioning-policy.md).

## [Unreleased]

### Added

- [Documentation](https://sabariiyyappan.github.io/FaultLine/docs/): install, quickstart, a tutorial from a failure to a guarded fix, task guides, concepts, and a
  reference that is generated from the code. It replaces `docs/connect-your-stack.md`.

### Changed

- A short [roadmap](ROADMAP.md) replaces the project plan, and [`docs/results`](docs/results) has an index. Notebooks of
  finished experiments stay in v0.3.0.

### Removed

- The `experiment` and `bench` commands, which only produced FaultLine's own evidence. Install v0.3.0 to repeat a
  published experiment (ADR 0019).
- From the Python API: `NativeRandomness`, `FailureSource`, `Tracker`, `ArtifactStore`, `LocalArtifactStore`, and the
  store's `link` and `links`. No command used them. File formats are unchanged.

### Fixed

- A wrong capsule ID, plan file, `list --state`, or `capture -p` setting now gives a one-line message and exit code 2.
  It printed a Python traceback and ended with 1.

## [0.3.0] - 2026-12-30

Any connected stack can now prepare training data from its own recordings.

### Added

- `faultline repair prepare` works for any stack that supplies `Demonstrations`: how many recordings it has, and
  how to write one with a change applied. FaultLine chooses the copies and records their origin
  (ADR 0018, [guide](docs/connect-your-stack.md#prepare-training-data)). The toy stack has them too.

### Changed

- `RepairBackend` only trains, and is optional. Code from its `prepare` moves to `Demonstrations.write`.
- `faultline repair prepare` refuses an output directory that is not empty.

## [0.2.0] - 2026-12-27

From a captured failure to a guarded fix: validate, minimize, promote, prepare training data, compare
checkpoints, and gate releases. Shown once end to end on a real policy, Diffusion Policy on PushT, with
a failure we caused ourselves.

### Added

- `faultline accept` records that a team accepts a repair, so that `faultline gate` guards it (ADR 0017).
- `faultline gate` checks whether a new checkpoint brings back an accepted fix's failure. Clean episodes are
  reported, and decide only with `--clean-limit`. It answers passed, blocked, or cannot tell, with exit codes 0, 1, and 3 (ADRs 0016 and 0017).
- A GitHub Action (`action.yml`) runs the gate and writes its result to the run's summary page.
  `faultline gate --markdown` writes the same summary to a file.
- The toy policy loads its colour thresholds from the JSON file in `FAULTLINE_POLICY_CHECKPOINT`.
- `faultline baseline` measures how often a policy fails clean episodes, and `faultline validate` reruns
  captured failures with fresh noise to decide which are more than chance. Exact binomial tests at 5,
  10, 20 and 40 attempts, Benjamini-Hochberg across capsules, resumable (ADR 0012).
- First validation results on a real stack ([write-up](docs/results/pusht-validation.md)): of three
  captured PushT failures, two were rejected, one is flaky, and none was confirmed.
- First repair of a real policy ([write-up](docs/results/pusht-repair.md)): not verified. The promoted
  PushT failure fell from 33 to 12 of 40, but clean failures rose from 17 to 23, above the allowed margin.
- Second attempt with longer training ([write-up](docs/results/pusht-repair-2.md)): passed the rules set before
  the run. The failure fell from 33 to 11 of 40, and clean failures stayed at 11 of 40.
- First release gate on a real policy ([write-up](docs/results/pusht-gate.md)): `faultline gate` blocked the
  original PushT checkpoint (10 of 10 reruns failed) and passed the repaired one (13 of 40).
- A control for FaultLine's training data ([write-up](docs/results/pusht-data-comparison.md)): under the PushT
  failure's loss of red, a policy trained on it failed 28 of 100 new scenes, one trained on the same amount
  of ordinary data 87. One failure, caused by us, and one training run each.
- PushT has visual perturbations: brightness, colour, and camera shift.
- `faultline minimize` finds the smallest perturbation that still causes a confirmed failure, records
  it as a linked capsule, and validates it again with fresh noise. `faultline promote` names a
  confirmed capsule as a regression case, and `faultline retire` ends its use (ADR 0014).
- `faultline repair plan` fixes what a repair may train on and how it is judged; `repair prepare` and
  `repair train` use a stack's `RepairBackend`; `faultline verify` pairs the old and the new checkpoint
  on the same capsules, their region, held-out conditions, and clean episodes, and reports them side by
  side without a verdict (ADRs 0015 and 0017).
- `faultline-pusht` can repair its policy with LeRobot, and loads another checkpoint through
  `FAULTLINE_POLICY_CHECKPOINT`.
- Failure modes beyond timeouts (ADR 0013): `DroppedObjectOracle` flags failed episodes in which an
  object slips from the gripper and falls, and the LIBERO stack uses it. Replay, `rerun`, `diff`,
  `baseline` and `validate` now ask the oracle that flagged a failure instead of comparing only how
  the episode ended.
- Dropped objects on two LIBERO tasks ([write-up](docs/results/libero-drops.md)): three drops replayed
  exactly and all three are flaky, so none was confirmed. One of six checked drops was a false alarm.
- Reset check (ADR 0011): `faultline diff` and `faultline adapter check` (`reset_after_use`) compare the
  environment's own reset on a new scene, after some steps, and with the capsule's saved start.
  Restoring a snapshot hid such faults; the drift bench's soft-reset bug on LIBERO is now reported.
- Divergence reports carry a `verdict` (reproduced, explained, or unexplained). `faultline diff` prints
  it, and the drift bench counts the three separately.
- Drift bench results ([write-up](docs/results/drift-bench.md)): FaultLine passes both pre-registered
  criteria. It reproduced or explained 71 of 72 failures after a setup change, against 54 for a
  hand-built setup, and named the cause of 9 of 10 planted bugs, against 3 for a plain diff. It
  missed a reset bug, which its restore masks.
- `faultline.Recorder` records failures from a test loop FaultLine does not run, including parallel
  episodes, loops without a seed, and steps before the first inference. `Recorder.for_stack` uses an
  installed stack so that new capsules can be replayed as far as their evidence allows (ADR 0008).
- `faultline adapter new` creates an installable adapter package that runs as generated.
- Guide: [Connect your own stack](docs/connect-your-stack.md).
- `faultline adapter check` names missing methods and wrong return types, and prints the usual cause
  of each failed check.
- `faultline-pusht`: Diffusion Policy on PushT, a second real stack, first written by an agent that had
  only the guide ([results](docs/results/pusht-diffusion.md)).
- `faultline.placeholders.RandomPolicy` lets an environment be checked before the model is connected.
- `faultline adapter check` warns when the test episode never moved an object.
- `faultline capture` reports each finished episode.
- `faultline bench capture --recorder` measures the recorder's overhead in a plain loop.
- `faultline experiment reproduction` reports progress and the time left after every episode and capsule, and
  `--resume` continues an interrupted run with the same settings.
- The reproduction report records the result of every seed-only and fresh-noise attempt.
- The drift bench (`faultline experiment drift-capture`, `drift`, `drift-bugs`) compares FaultLine
  with a careful team after the setup changed, and with ten planted bugs
  ([protocol](docs/results/drift-bench/protocol.md)).
- Async inference in the rollout loop (`RolloutControl.arrival_delay`): chunks arrive while the robot
  keeps acting. Capsules record each chunk's delay, and reruns repeat it.
- `faultline-maniskill`: ManiSkill3 `PushCube-v1` with physics on the GPU or the CPU, a PPO policy
  trained for the drift bench, and its trainer (`python -m faultline_maniskill.train`).
- `NativeRandomness`: a policy adapter can draw noise from its own library's generator, the way a team
  does without FaultLine, and report what it drew. The PushT and LeRobot adapters support it.

### Changed

- Environment adapters must allow `build()` after `close()`.
- Capsule schema **0.2.0**: `InferenceRecord.arrival_delay_steps` (async inference), and the
  `null` seed and step budget below. Capsules written with 0.1.0 still load.
- `EpisodeInfo.seed` and `max_steps` may be `null`, meaning "not recorded". Capsules from v0.1.0 load
  with the same IDs.
- `replay`, `rerun`, and `diff` say which evidence a capsule lacks instead of failing with a
  traceback. Reruns with captured noise are refused if a stochastic policy's noise was not recorded.
- **Breaking:** `CaptureSession` takes a `StackDescription` (see `describe_adapters`) instead of two
  adapters, and `EpisodeContext` carries an `EpisodeInfo` instead of an `EpisodeSpec`.
- **Breaking:** the unused `RunnerAdapter` protocol is removed.
- `faultline experiment reproduction` gives every failure its own policy noise seeds; before, all
  failures shared one set. Runs started with an older version cannot be resumed.

### Fixed

- Saved reports made before a field was added to their format load again. The store compared their ID
  with the current format, so `faultline gate` could not use an older verification and answered "cannot tell".
- With MuJoCo 3.17 on Linux, closing one toy environment corrupted the images of another open one.
  `verify` and `gate` keep two open, so they could judge a checkpoint on garbage images.
- Divergence diagnosis compares the recorded policy noise even when no adapter channel declares it.
- `faultline adapter check` no longer fails the identity check when a simulator prints to stdout.
- `faultline adapter check` accepted a restore that was wrong in the same way every time, because it
  compared restored runs only with each other. Run the check again for your own adapters.
- Reruns of capsules captured with a ring buffer used fresh noise instead of the captured noise.
- Scalar arrays came back from a capsule with shape `(1,)`.

## [0.1.0] - 2026-12-18

First usable release: plan steps A to D, end to end on a toy MuJoCo reference stack.

### Added

- Public contracts as pydantic models with generated JSON Schemas: capsule manifest, step and
  inference records, perturbation spaces, construction recipes, capabilities, reproduction
  results, divergence reports, calibrations, and conformance reports.
- Content-addressed, immutable failure capsules with safe loading (checksums, path containment,
  no pickle) and a SQLite index with aliases, lifecycle states, links, and attempt history.
- Adapter protocols for policies, environments, runners, oracles, failure sources, repair
  backends, trackers, and artifact stores; stacks are discovered through entry points.
- Capture with two-sided join validation, a ring buffer, scene snapshots, captured policy noise,
  and per-step perturbation draws (`faultline capture`).
- Action replay, policy rerun with captured or fresh noise, and a seed-only baseline, with
  reproduction levels capped by capabilities and Wilson intervals (`faultline replay`, `rerun`).
- Divergence diagnosis: per-channel calibration, causal-order first divergence, and confirmation
  by substitution (`faultline calibrate`, `diff`).
- Adapter conformance kit that measures capabilities and gates CI (`faultline adapter check`).
- Capsule vs seed-only reproduction experiment (`faultline experiment reproduction`) and the first
  toy-stack results.
- `faultline-mujoco`: a vision-based, chunked, stochastic toy pushing stack with camera, lighting,
  and observation-noise perturbations.

[0.3.0]: https://github.com/SabariIyyappan/FaultLine/releases/tag/v0.3.0
[0.2.0]: https://github.com/SabariIyyappan/FaultLine/releases/tag/v0.2.0
[0.1.0]: https://github.com/SabariIyyappan/FaultLine/releases/tag/v0.1.0
