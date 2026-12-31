# FaultLine Project Plan

## 1. What we are building

FaultLine is an open-source failure debugging and repair layer for learned robot policies. Robotics teams use it with **their own policy and their own benchmark** to capture failures, reproduce them, and fix them.

Its core idea is simple: a robot failure should not disappear after one unlucky rollout. FaultLine captures the failure as a durable **failure capsule** containing the information needed to replay what happened, rerun the policy under the same conditions, find where reproduction diverges, turn confirmed failures into regression cases, and verify repairs.

The product loop is:

1. A team's policy fails on the team's benchmark.
2. FaultLine captures the failure as a versioned capsule.
3. FaultLine replays the recorded actions to test whether the environment can reproduce the trajectory.
4. FaultLine reruns the policy from the captured condition to measure how often the failure happens again.
5. If reproduction differs, FaultLine locates the first divergence and identifies which layer changed.
6. A confirmed failure can be minimized and promoted into a regression case.
7. FaultLine prepares repair data where valid examples can be produced and hands it to the team's own trainer.
8. The team trains its policy as it sees fit. FaultLine tests the result on the same capsules, clean tasks, and held-out conditions.
9. FaultLine shows both policies side by side, with paired statistics that separate a real change from noise. The team decides whether it is good enough.

FaultLine is **one tool for the whole problem**. A team should not need five projects to run an evaluation, record it completely, check that the recording is complete, re-execute a failure, find where a rerun diverged, compare policy versions, and gate a release. Other open-source tools solved parts of this well; FaultLine takes in their ideas, and their code where that is better, and credits them (section 9). What no other tool does, and what FaultLine is judged on, is complete capture, verified restore, faithful re-execution, and divergence diagnosis.

Simulation comes first. Real-robot support is a later stage, because a physical scene cannot be restored exactly.

**Product statement:** FaultLine captures robot-policy failures as replayable capsules, so teams can reproduce, diagnose, shrink, and regression-test failures on their own stack, and prove that a fix worked, even when the original seed does not reproduce them.

---

## 2. Problem

Robot-policy failures are difficult to debug because a seed is often not enough to recreate a rollout.

Several independent sources of variation can change the outcome:

- stochastic policies such as SmolVLA sample fresh action noise;
- simulator reset behavior can change the actual starting scene;
- furniture, object, camera, or robot state may not be fully represented by the saved seed or nominal initial state;
- soft and hard resets can produce slightly different observations;
- MuJoCo, LIBERO, LeRobot, preprocessing, model, or runtime versions can change behavior;
- two policy versions can accidentally be evaluated from different initial states;
- GPU execution may not be bit-identical even when the high-level configuration matches.

The result is a common debugging failure mode:

**A rollout fails → the team saves the seed → the same seed passes later → the failure cannot be investigated reliably.**

Aggregate success rates do not solve this. They tell a team that behavior changed, but not how to reconstruct a specific failure.

FaultLine's core engineering problem is therefore **failure reproducibility**, not another benchmark dashboard or another regression statistics package.

### What our first experiment showed

On one LIBERO task with SmolVLA, all 20 evaluated capsules replayed exactly. Rerunning the saved seed with new policy noise reproduced clean failures in 76% of tries, and perturbation failures in every try ([results](docs/results/libero-smolvla-reproduction-seed0.md)).

Two conclusions shape this plan:

- Capsules matter most for failures that depend on the policy's randomness. Where a seed already works, replay alone adds less.
- Exact replay is the base, not the whole product. The larger value is the full path from a failure to a verified fix.

### What three stacks showed, and what they did not

Capsules brought back every evaluated failure exactly on the toy stack, on SmolVLA with LIBERO, and on Diffusion Policy with PushT. Seed-only reruns did not (0 of 60 tries, 76%, and 64%). But on all three, the only thing the seed missed was the model's noise. The simulators were deterministic, ran on the CPU, and ran in step with the model. A careful team that keeps the seed, initial state, noise seed, and every action gets the same result, and the scene snapshot added nothing. The drift bench then reran failures after a change of hardware, library version, model timing, or physics backend. There a hand-built setup of seeds and logs lost 18 of 72, and FaultLine reproduced or explained all but one (`docs/results/drift-bench.md`).

So beating seed-only is not enough. Teams lose failures when **something changed**: a library upgrade, another machine, GPU physics, model-server timing, a reset that does not repeat, or a preprocessing bug. Careful teams also miss state without knowing it: robosuite's sensor readings in LIBERO, pymunk's restore in PushT, and in other projects, seeds that were requested but never applied and normalization statistics that were silently missing. Recording is not the hard part; knowing that the recording is complete is. Stage 4 of the roadmap (section 17) tests FaultLine under such changes against a careful-team baseline, with pass and stop rules fixed in advance.

---

## 3. Scope boundary

FaultLine covers the problem space of a robot-policy failure, from the evaluation run in which it appears to the release that must not bring it back. It is one tool, not a layer that depends on other evaluation projects.

FaultLine's own core, which no other open-source tool provides (section 23):

- complete capture of robot, simulator, and policy state, and a capability model that **measures** whether the capture is complete (the adapter check);
- action replay versus policy rerun, including from the middle of an episode;
- replay fidelity measurement, and first-divergence localization confirmed by substitution;
- the recorder, adapter contracts, and template that let a team connect its own policy, environment, test loop, and trainer.

FaultLine also covers, taking in ideas and code from other open-source tools under the rules of section 9:

- running evaluations: campaigns, resumable and sharded runs, pinned environments;
- a complete, schema-versioned run record: chunks as produced and actions as executed, latency, applied seeds;
- run linting: missing seeds or revisions, repeated actions, outlier episodes;
- paired statistics for comparing policy versions;
- regression cases and a release gate;
- failure discovery, validation, and minimization;
- repair data, hand-off to the team's trainer, and verification of the checkpoint that comes back.

FaultLine does **not** build:

- a model training framework or a policy library: LeRobot stays a library dependency (section 11), and teams bring their own trainer;
- a simulator or a benchmark;
- a general MLOps platform or experiment tracker; it exports to W&B and similar tools;
- a red-teaming attack catalogue.

---

## 4. Core architecture

FaultLine has six core subsystems.

### 4.1 Capture layer

The capture layer observes an existing rollout and creates a failure capsule when a failure or interesting event occurs.

It must capture enough information to answer two different questions later:

- Can we reconstruct the physical execution that happened?
- Can the policy be rerun from the same effective condition?

#### Two ways to capture

- **Level 1, Record:** the team keeps its own test loop and calls a FaultLine recorder at episode start, inference, step, and episode end.
- **Level 2, Connect:** the team provides a policy adapter and an environment adapter, and FaultLine runs the episode with its small reference loop.

Both use the same capture path and produce the same capsule format. Section 10 describes what each level provides.

#### Capture topology

The policy and the environment may run in one process or in separate ones, for example a model server on a GPU host and a simulator in a container. Capture therefore has two sides:

- **Environment side:** construction recipe, simulator state, robot/object state, observations, executed actions, outcome, and perturbation random draws.
- **Policy side:** policy identity, processed model input, stochastic input, RNG state, predicted action chunks, and chunk boundaries.

Both sides emit records keyed by the same join key: evaluation ID, episode ID, step index, chunk index, and sequence number. The capsule writer joins them and rejects a capsule whose two halves do not align, rather than silently producing a partial capsule. If a server batches several episodes into one forward pass, the stochastic input must be recorded per episode, not as one tensor for the whole batch.

#### Capture overhead and ring-buffer mode

Capture overhead must be measured and reported per stack, with a target of a small single-digit percentage slowdown versus uninstrumented rollouts. By default, capture keeps a bounded in-memory ring buffer of recent steps and persists it only when an oracle flags a failure or interesting event. This makes always-on capture practical for large campaigns.

### 4.2 Capsule store

A capsule is the central FaultLine artifact. It has a stable ID and immutable provenance.

The store manages capsule metadata, large trajectory/media artifacts, reproduction attempts, repair lineage, and regression status.

The local store remains the source of truth. W&B, Hugging Face, CI systems, or company object stores are optional mirrors or consumers.

#### Capsule identity

A capsule's ID is the content hash of its canonical manifest, which itself references artifacts by content hash. Identical evidence yields the same ID, so deduplication and integrity checks are automatic and tampering is detectable. Human-readable aliases (for example `libero-spatial-t3-camera-tilt-001`) map to IDs and may change; IDs never do.

#### Capsule lifecycle

A capsule's evidence is immutable. Its status is not: status, reproduction attempts, and links live in the store and reference the capsule ID. Every capsule moves through one explicit state machine:

```
candidate ──► validated ──► confirmed ──► minimized ──► promoted ──► repaired ──► verified
    │             │                                        │                       │
    └► rejected   └► flaky (failure rate not elevated)     └► retired              └► regressed
```

- **candidate:** captured by an oracle, not yet rerun;
- **validated / rejected / flaky:** after selective reruns, the failure rate is or is not reliably elevated;
- **confirmed:** validated with a recorded reproduction level;
- **minimized:** a smaller tested condition has been derived and linked as a child capsule;
- **promoted:** a named regression case;
- **repaired / verified / regressed:** a new checkpoint was compared on this case, the team accepted it as a fix (ADR 0017), or a later checkpoint fails it again;
- **retired:** intentionally removed from active regression suites, with a reason.

Every transition is recorded with time, actor, and the evidence that justified it.

### 4.3 Replay and rerun engine

FaultLine supports two separate operations.

**Action replay** restores the captured environment and feeds the exact recorded actions back into the simulator. This tests whether the environment and simulator state were captured faithfully.

**Policy rerun** restores the captured environment but lets the policy generate actions again. This measures whether the captured condition exposes a repeatable policy weakness under fresh policy stochasticity.

These two results must never be conflated.

**Cross-version replay** restores an existing capsule on newer dependency versions (for example a new LeRobot, MuJoCo, or LIBERO release) and compares the result to the original. This detects regressions caused by infrastructure changes rather than by the policy, and is a first-class operation alongside replay and rerun.

### 4.4 Divergence engine

If a replay or rerun differs from the original rollout, FaultLine locates the earliest step where the trajectories stop matching and reports the layer where divergence first appears.

The comparison order is:

1. restored simulator and scene state;
2. robot and object state;
3. rendered observations and camera configuration;
4. processed model input;
5. policy stochastic input such as SmolVLA action noise;
6. predicted action chunk;
7. executed action;
8. next simulator state and task outcome.

The goal is not merely to say "replay failed." The goal is to say **where reproduction stopped being faithful**.

#### Tolerance calibration

Tolerances are measured, not guessed. For each stack, FaultLine runs a calibration procedure: restore and replay known-good rollouts repeatedly on the same hardware and versions, measure the natural noise floor of every comparison channel, and set per-channel tolerances from that distribution with a documented margin. Calibration results are versioned artifacts and every reproduction report references the calibration it used. Tolerances are recalibrated whenever a pinned dependency, hardware class, or rendering backend changes.

#### Meaningful divergence and causal confirmation

Harmless floating-point drift often appears long before anything that matters, so the first channel to exceed its tolerance is only a **candidate** divergence. A divergence is **meaningful** when it is causally connected to the change in outcome.

FaultLine confirms this by substitution: at the candidate step and layer, it injects the original recorded value (for example the original observation, model input, stochastic input, or action chunk) back into the replay and continues. If the original outcome then reappears, that layer is confirmed as the cause of the difference; if not, FaultLine moves to the next candidate. The divergence report states whether its conclusion is confirmed by substitution or only observed.

#### Deterministic verification mode

GPU kernels may not be bit-identical across runs. For exact-replay checks, FaultLine offers a verification mode that enables deterministic framework settings or runs inference on CPU, and records which mode was used. Results from different modes are never compared as if they were exact.

### 4.5 Validation and minimization engine

A single failed rollout is only a candidate failure.

FaultLine reruns only selected candidates, using fresh policy stochasticity, to estimate whether the condition has an elevated failure rate. It should use mature statistical primitives rather than custom significance math.

Validation is selective and adaptive. Broad evaluation uses one rollout per condition; repeated runs are spent only on suspicious failures.

After confirmation, the minimizer removes or reduces perturbations while repeatedly checking that the failure remains statistically reproducible. The result is a smaller tested failure condition, not a fake exact threshold such as "8.73 degrees always fails."

#### Statistical decision rules

Every decision uses an explicit, pre-declared rule that is recorded with the result:

- **Reference rate:** "elevated" is always relative to the clean failure rate of the same task, policy, and initial-state set, measured and stored as a baseline artifact.
- **Validation (ADR 0012):** a candidate is validated when an exact binomial test shows its failure rate above the reference rate plus a declared margin. It is rejected when the test shows it below, and marked flaky when the budget runs out first. Wilson bounds were the first choice, but with several looks they confirm chance failures up to 14.5% of the time instead of 5%.
- **Adaptive stopping:** reruns use a sequential test with a declared error rate, so stopping early does not inflate false confirmations.
- **Many candidates:** discovery produces many candidates, so confirmations within a campaign are controlled for false discovery rate (Benjamini–Hochberg by default) and the campaign reports how many confirmations are expected to be false.
- **Minimization:** each shrinking step is a new test, so minimization runs under a fixed per-capsule error and rollout budget, and a minimized capsule must be re-validated independently before it is promoted.

Statistics use established, published methods (Wilson intervals, exact McNemar and Fisher tests, Holm and Benjamini-Hochberg corrections, clustered bootstrap), several taken in from Provael and policy-diff (section 9). FaultLine does not invent significance tests.

### 4.6 Repair and verification layer

FaultLine converts confirmed failures into targeted repair examples, stores the lineage from each example back to its capsule, and hands the data to the team's trainer. The team's `Demonstrations` say how to write its own recordings (ADR 0018); a `RepairBackend` can start the trainer, with LeRobot fine-tuning as the reference. FaultLine does not train models itself.

The repaired checkpoint is then evaluated against:

- the original confirmed failure capsules;
- clean benchmark conditions;
- held-out perturbations not used for repair.

The baseline policy is rerun on the same capsules as a control. A lucky pass by the repaired policy does not count as a fix unless it improves beyond the baseline rerun behavior.

---

## 5. The failure capsule

The capsule is the main product artifact.

A useful capsule should contain five classes of evidence.

### 5.1 Policy identity

- model and checkpoint identifier;
- immutable model revision or content hash where possible;
- policy configuration;
- preprocessing/processor revision;
- action-chunk configuration;
- policy library name and revision (for example LeRobot);
- PyTorch/CUDA/runtime information needed to interpret reproduction results.

### 5.2 Environment identity

- benchmark, suite, task, and task version;
- benchmark and simulator versions (for example LIBERO and MuJoCo);
- test-loop (runner) name and version, and container image digest when one is used;
- reset mode and initial-state identifier;
- environment seed;
- perturbation configuration.

### 5.3 Restorable scene state

Restoring a scene needs two separate things, because a physics state snapshot can only be loaded into an identical simulator model.

**Construction recipe** — everything needed to rebuild the same simulator model before any state is loaded:

- task definition and scene description, with content hashes;
- every perturbation applied at build time (for example camera placement, lighting, textures, object layout), with its parameters;
- asset versions and hashes;
- rendering backend and resolution.

**Dynamic state** — where the simulator exposes it, capture:

- MuJoCo simulator state;
- robot state;
- movable object poses and state;
- fixed/furniture transforms that can affect observations;
- camera extrinsics/intrinsics relevant to the policy;
- task-specific environment state;
- any additional reset counters or state needed to restore the same effective scene.

**Perturbation randomness** — per-step perturbations such as observation noise are themselves random. Their random draws (or the seeded generator state that produced them) must be captured per step, just like policy noise.

Which fields are required depends on the simulator and must be found by experiment; ADR 0006 records the answer for LIBERO. FaultLine should not claim complete restoration for a stack until replay tests prove it.

### 5.4 Stochastic policy state

Policies that sample their actions must accept their random input explicitly to be rerun exactly. SmolVLA, for example, accepts a noise tensor during action sampling. FaultLine uses that mechanism instead of trying to infer the noise later.

For every policy inference event needed for exact reconstruction, the capsule should preserve:

- the sampled noise or equivalent stochastic input;
- relevant RNG states;
- action-chunk boundaries;
- the predicted action chunk;
- the actions actually executed from that chunk.

This allows FaultLine to distinguish environment nondeterminism from policy stochasticity.

### 5.5 Rollout evidence

- success/failure outcome;
- observations needed for comparison;
- robot/environment state trajectory, including per-step end-effector pose and task-relevant object poses (required for divergence and trajectory visualization);
- predicted and executed actions;
- episode length and termination reason;
- step timestamps where available;
- rollout video for failures and selected controls;
- checksums for important artifacts.

---

## 6. Reproduction levels

FaultLine must not promise bit-for-bit replay in stacks where that cannot be guaranteed.

Each reproduction attempt should receive a level:

- **Exact execution replay:** recorded actions and captured simulator state reproduce the rollout within strict configured tolerances.
- **Trajectory replay:** the important robot/object trajectory and outcome reproduce within tolerances even if pixels or floating-point values differ.
- **Statistical reproduction:** exact trajectory replay is not achieved, but restoring the condition causes a reliably elevated failure rate across policy reruns.
- **Not reproduced:** the available capsule evidence is insufficient to reproduce the behavior.

The level, tolerance settings, calibration reference, and verification mode are part of the evidence, not hidden implementation details.

---

## 7. Reference stack

FaultLine is proven on a public reference stack so that anyone can check its claims. The reference stack connects through the same contracts as a company's private stack (section 12) and is never a dependency of the core.

- **Policy:** SmolVLA, through LeRobot.
- **Environment:** LIBERO.
- **Test loop:** FaultLine's small reference loop.
- **Perturbations:** camera pose and lighting today; observation noise later, expressed in the typed perturbation space of section 8.
- **Repair:** LoRA/parameter-efficient fine-tuning through the existing LeRobot training path.
- **Repair dataset format:** LeRobotDataset v3.
- **Local storage:** SQLite for metadata, Parquet for step data, and ordinary files for large artifacts (section 13).
- **Optional mirrors:** W&B for tracking and Hugging Face Hub for distribution.

A toy MuJoCo stack runs the whole core on a laptop and in CI without a GPU.

Search is not the product: reproducibility is. FaultLine still needs a solid, budget-aware default for finding failures, described in section 8, and other tools may also produce failures that FaultLine captures.

---

## 8. Failure discovery

Failure discovery is a pluggable subsystem behind the FailureSource contract (section 12). FaultLine ships a strong default discovery engine grounded in established techniques, but it does not compete with dedicated red-teaming or release-gating tools; it ingests their findings as candidate capsules.

Discovery is deliberately bounded. A team's normal tests already supply failures, so connecting stacks, validation, and repair come first (section 17). Discovery v1 exists to add a steady supply of distinct failures and must not grow into a general search platform.

### 8.1 Typed perturbation space

All discovery, minimization, and repair operate over one typed, bounded, versioned perturbation space. Each axis has a name, type (continuous, discrete, categorical), units, bounds, and a nominal value. The space definition and the sampled point are stored in every capsule.

FaultLine should reuse existing robustness-suite axes and generators rather than invent its own. LIBERO-Plus covers object layout, camera viewpoint, robot initial state, language, lighting, background, and sensor noise. LIBERO-PRO covers objects, initial states, instructions, and environments. Their licenses and compatibility with the pinned LeRobot/LIBERO versions must be confirmed before adoption. The reference stack starts with camera pose and lighting; observation noise comes later.

Discovery runs on top of the benchmark's fixed initial states rather than replacing them: every sampled point is a fixed initial-state ID plus a perturbation. This keeps results comparable with standard evaluations and keeps baseline and repaired policies paired on identical starting conditions.

### 8.2 Stage 1: space-filling sweep

Cover the perturbation space evenly with Latin Hypercube or Sobol sampling, one rollout per point. This produces a coarse failure map cheaply and avoids the clustering and gaps of pure random sampling. The two-stage structure follows RoboGate's coarse-then-boundary design.

### 8.3 Stage 2: adaptive refinement

The remaining budget is split across refinement strategies:

- **Boundary sampling:** concentrate rollouts where the estimated success rate is in the transition zone (roughly 30–70%), using a simple surrogate model over the Stage 1 results. This maps where the policy starts to break.
- **Quality-diversity archive (MAP-Elites):** keep the best failure per cell of a descriptor grid (for example perturbation axis, task phase such as approach/grasp/transport/place, and first divergence layer) so discovery returns many distinct failure modes rather than many copies of one.
- **Smallest-failure search (later phase):** Bayesian optimization or CMA-ES to find the smallest perturbation that still fails, following falsification practice.

### 8.4 Failure oracles and interesting events

Task success is one oracle among several. The default oracle set also flags timeouts, dropped or displaced objects, collisions or excessive contact force, joint-limit violations, stalls and oscillation, and near-misses (success at the last moment).

Rollouts can also be flagged as interesting from policy uncertainty, even when they succeed. Flow-matching policies such as SmolVLA allow resampling action chunks with fresh noise, so action-chunk disagreement (in the spirit of FIPER's action-chunk entropy and STAC) is a cheap signal. Learned failure predictors such as SAFE are deferred until FaultLine has enough labelled rollouts.

### 8.5 Failure-mode clustering

Before validation, candidates are grouped into failure modes using perturbation parameters, task phase, outcome oracle, and trajectory features. Representatives of each cluster are validated first, so the rerun budget goes to distinct failures rather than duplicates.

### 8.6 Plausibility ranking

Following the adaptive-stress-testing idea of finding the most likely failure rather than the most extreme one, candidates are ranked by how small and realistic their perturbation is. A failure under a 3° camera shift is more valuable than one under a 40° shift.

### 8.7 External failure sources

The same FailureSource contract ingests candidates from red-teaming findings (for example Provael's reports, read as files), LIBERO-Plus/LIBERO-PRO runs, real-robot logs, user bug reports, and company scenario generators. All sources flow into the same validation path.

### 8.8 Budget and phasing

Compute is the main constraint. RoboGate-scale studies use tens of thousands of rollouts; FaultLine on single-GPU Colab sessions should expect hundreds to low thousands. The first capture experiment must measure rollout cost so the discovery budget is set from data. A simple allocator splits the budget between Stage 1 coverage and the Stage 2 strategies, shifting toward whichever strategy is producing new distinct failure modes.

- **v1:** typed space, Latin Hypercube sweep, boundary sampling, small MAP-Elites archive, extended oracles, clustering.
- **v2:** Bayesian optimization or CMA-ES smallest-failure search, uncertainty-based interesting-event signals, importance-sampled estimates of failure probability under a realistic operating distribution.

### 8.9 Explicitly out of scope for now

- RL adversaries that learn to break the policy (high compute cost);
- differentiable-simulation or differentiable-rendering failure search (requires a differentiable stack);
- adversarial patches and language jailbreaks (Provael's domain);
- trained failure predictors before labelled data exists.

The research behind these choices must be verified against the full papers before any claim from them is used in published results.

---

## 9. Learning from other open-source tools

FaultLine does not call or depend on other robot-evaluation projects. It takes in their functionality, reimplemented in FaultLine's contracts or copied where that is better, and credits them (ADR 0010).

**Rules:**

- Prefer reimplementing from the documented behavior. Copy code only when it is substantial and well tested, after reading the whole file and confirming its license at that commit.
- Copied code keeps its copyright and license header and is listed in `THIRD_PARTY_NOTICES.md` with its source repository, commit, license, and what was changed. Apache-2.0 NOTICE text is carried over where it exists.
- Reimplemented ideas are credited in `docs/acknowledgements.md` and in the docstring of the module that implements them.
- Libraries that are not evaluation tools (LeRobot, simulators, NumPy, PyTorch) stay ordinary dependencies of adapters, never of the core.

| Project | License | What FaultLine takes in | When |
| --- | --- | --- | --- |
| **Provael** | Apache-2.0 | Paired statistics (exact McNemar on matched pairs with Holm, task-clustered bootstrap, Fisher exact with Benjamini-Hochberg); recording the applied policy seed, or none; scene digest at the first step; run manifest with a lock-file digest | Stage 4 |
| **Inspect Robots** | MIT | Chunks as produced and actions as executed, and inference latency, in a schema-versioned record; non-blocking Rerun export; a static compatibility check of policy and embodiment | Records in stage 4; the rest after it |
| **Rollout Doctor** | MIT | Run linting: missing seeds or revisions, repeated actions, latency summary, outlier episodes | After stage 4 (`faultline lint`) |
| **policy-diff** | Apache-2.0 | A minimal per-episode JSONL format; paired per-task tests stratified by initial state; "likely real / possible / noise" verdicts; failure signatures | After stage 4 (`faultline compare`) |
| **robogate / PhysicalAIInfra** | BSD-3-Clause | Incident → scenario → replay → assert → gate with a content hash; a known-bad fixture that must turn the gate red | Stage 7 (`faultline gate`) |
| **AllenAI vla-evaluation-harness** | Apache-2.0 | Pinned container recipes per benchmark; sharded, resumable runs; a split between benchmark and model server; a check for missing normalization statistics | Recipes and the check when LIBERO runs in stage 4; the rest after |
| **Hugging Face LeRobot** | Apache-2.0 | Kept as a library dependency of adapters and of the repair backend: policies, processors, datasets, trainer | Unchanged |
| **W&B, Hugging Face Hub** | — | Export targets for tracking and for checkpoints and datasets | Unchanged |

### Upstream-first engineering

When a dependency FaultLine keeps, such as LeRobot, LIBERO, or a simulator, does not expose a hook FaultLine needs (snapshot state, model noise, a recording field), the preferred path is:

1. prove the missing hook with a small local patch;
2. design the narrowest reusable interface;
3. submit it upstream;
4. keep only a compatibility shim in FaultLine until the upstream change is available.

Avoid a permanent private fork.

---

## 10. How a company connects its stack

A team does not replace its model, benchmark, test loop, or trainer. It connects them.

```
COMPANY SIDE (private)                        FAULTLINE CORE (same for everyone)

Level 1: own test loop + recorder ─────┐
                                       ├──►  capture ► capsule ► reproduce ► diagnose
Level 2: model adapter + sim adapter ──┘                                        │
                                                                                ▼
         own trainer  ◄──── repair data ◄──── prepare ◄──── validate, minimize
              │
              └──── new checkpoint ────►  verify (same capsules, clean tasks, held-out)
```

| Level | The team provides | The team gets | Limits |
| --- | --- | --- | --- |
| **1. Record** (built) | A few calls in its own loop: episode start, inference, step, episode end | Failure capsules with evidence and provenance, and inspection | No replay, reruns, or verified fixes |
| **2. Connect** (built) | A `PolicyAdapter` and an `EnvAdapter` that pass `faultline adapter check` | Replay, reruns, and divergence; later validation, minimization, and verification | Capped by measured capabilities (section 12.4) |
| **Training data** (optional) | `Demonstrations`: how to write its own recordings with a change applied, on top of Level 2 | Training data for a failure, and before/after evidence | Needs a source of valid example data (section 15) |

Level 1 shows value before anyone writes an adapter. A capsule recorded with identities alone stays evidence-only, even after the team adds adapters: it claims no replay capability, and state that was not recorded cannot be recovered. Once the adapters exist, the same recorder can use them (`Recorder.for_stack`) in the team's own loop. New capsules can then be replayed as far as their own evidence permits: a simulator snapshot, the policy noise, and a seed (ADR 0008).

### Steps for a new team

1. Install `faultline` next to the existing stack.
2. Add the recorder to the test loop and capture a first failure.
3. Create a starter package with `faultline adapter new` and replace its two adapters.
4. Run `faultline adapter check` to measure what the stack really supports.
5. Replay and rerun captured failures.
6. Optionally connect the trainer.

The [documentation](https://sabariiyyappan.github.io/FaultLine/docs/) walks through these steps.

### What stays private

Adapters, weights, observations, and capsules stay inside the company. FaultLine has no hosted service and sends no telemetry. Nothing leaves unless the team configures an export or mirror.

### When FaultLine runs the episodes

Replays, reruns, and verification need control of the episode, so FaultLine runs those itself through the Level 2 adapters. Its loop is deliberately small and is not an evaluation harness.

---

## 11. How FaultLine uses LeRobot

LeRobot is the **reference** policy library and trainer, and the one outside project FaultLine keeps as a library dependency (section 9), in adapters and in the repair backend, never in the core. Teams with their own equivalents connect those instead.

For the reference stack, FaultLine relies on LeRobot for:

- loading SmolVLA and future supported policies;
- matching preprocessing to the checkpoint;
- LIBERO environment behavior;
- SmolVLA action sampling with explicitly supplied noise;
- LeRobotDataset v3 repair datasets;
- normal fine-tuning and parameter-efficient training paths;
- future real-robot execution through LeRobot's hardware abstractions.

FaultLine's important addition is to preserve the data that LeRobot normally treats as transient during evaluation: simulator state, policy stochastic input, exact version provenance, replay evidence, and failure lineage.

For fair policy comparison, FaultLine should follow LeRobot's current LIBERO guidance: fixed initial states, matched seeds, hard resets for reproduction-sensitive runs, and paired evaluations that actually start from the same captured capsule rather than assuming the same seed implies the same scene.

---

## 12. Adapter contracts and capability model

FaultLine must be usable by robotics companies with proprietary policies, simulators, benchmarks, robots, runners, and trainers. SmolVLA, LIBERO, and LeRobot form the **reference stack**, not assumptions baked into the core. Section 10 describes the two levels at which a team connects; this section defines the contracts.

FaultLine is not a thin wrapper around one stack. Its value lives in the stack-agnostic core: capsule schema, provenance, replay versus rerun semantics, divergence localization, validation, minimization, regression promotion, and repair lineage. Adapters are thin translations between that core and a specific stack.

### 12.1 Core rule

The FaultLine core never imports SmolVLA, LIBERO, LeRobot, W&B, or any other integration directly. Integrations live in separately versioned adapter packages. First-party adapters receive no private APIs: a company adapter written against the public contracts gets exactly the same features, gated only by what its stack can actually do.

### 12.2 Adapter types

- **PolicyAdapter:** policy identity (model, checkpoint content hash, config, processor revision); episode reset; inference from an observation with an optional supplied stochastic input, returning the predicted action chunk plus an inference record (stochastic input used, RNG state, chunk boundaries); declared capabilities.
- **EnvAdapter:** environment identity (benchmark, task, versions, image digest); reset to a declared initial condition; step; observe; outcome; optional state snapshot and restore; optional application of a typed perturbation; declared comparison channels for divergence.

  An `EnvAdapter` is built from two layers (ADR 0009, proposed). An **engine layer**, one per physics engine (MuJoCo first, then SAPIEN or Isaac Lab when a stack needs them), saves and restores the engine's state, steps it, and renders. A **benchmark layer** adds tasks, initial conditions, success checks, perturbations, and any state the benchmark keeps outside the engine. Engine state alone is not enough: LIBERO's sensors and gripper, and pymunk in PushT, needed more. The layers are helper libraries, not a new contract, and the adapter check still measures every adapter.
- **Recorder:** the Level 1 contract. The team's own test loop reports episode start, inference, step, and episode end, so FaultLine captures without owning the loop. It shares one capture path with Level 2 (ADR 0008).
- **FailureSource:** anything that produces candidate failures (FaultLine's own discovery search, external red-teaming or robustness tools, real-robot logs, user bug reports).
- **FailureOracle:** decides whether a rollout is a failure or an interesting event. Benchmark task success is the default; companies add their own predicates.
- **Demonstrations:** writes a team's recordings, with the changes FaultLine asks for, in the team's own format (ADR 0018).
- **RepairBackend:** optional; starts a trainer. LeRobot fine-tuning is the reference.
- **ArtifactStore** and **Tracker:** backend-neutral storage (local, S3, GCS, internal) and experiment tracking (W&B, MLflow, internal).

### 12.3 Out-of-process and language-neutral adapters

Many company stacks are not Python, run on separate machines, or must keep model weights inside a restricted environment. Adapters are in-process Python today, and a Python adapter may already call a remote service. A small, versioned, language-neutral protocol is **deferred until a real user needs it**, so that it is designed against a real stack. It would let a company expose its policy server, simulator, or robot controller (for example C++, ROS 2, or an internal inference service) without moving code or weights into FaultLine.

### 12.4 Capability model

Adapters declare capabilities. FaultLine enables features and caps the achievable reproduction level based on them, instead of failing or overclaiming.

| Capability available | FaultLine features enabled | Best achievable reproduction level |
| --- | --- | --- |
| Simulator snapshot/restore **and** supplied policy stochastic input | Action replay, exact policy reconstruction, policy rerun, full divergence | Exact execution replay |
| Simulator snapshot/restore, no stochastic-input control | Action replay, policy rerun, divergence up to the policy boundary | Trajectory replay |
| No snapshot/restore, re-stageable initial condition (sim reset by ID, physical re-staging) | Policy rerun, validation, minimization | Statistical reproduction |
| Logging only (for example a field robot) | Capture, provenance, evidence inspection, divergence against logged channels | Not reproduced, with explicit evidence of what is missing |

A Level 1 connection on its own falls in the last row: it records evidence but cannot reproduce anything until adapters are added.

Capsules record the capabilities in effect when they were captured, so readers know what the capsule could and could not support.

### 12.5 Declared comparison channels

The eight-layer divergence order in section 4.4 is the default for simulator stacks. Adapters declare their own ordered comparison channels (for example scene state, robot state, camera observation, model input, stochastic input, predicted action, executed action, outcome), each with a type, units, and default tolerance. The divergence engine walks whatever channels the adapter declares, so proprietary observation and state types work without core changes.

### 12.6 Adapter conformance kit

Declared capabilities are verified, not trusted. FaultLine ships a conformance kit that any adapter, including first-party ones, must pass:

- identity stability across repeated calls and processes;
- snapshot, restore, and step equality within declared tolerances;
- repeatability of inference under the same supplied stochastic input;
- correct lifecycle callback ordering under interruption and resume;
- schema validity of every emitted record.

The kit reports the **measured** capability set. FaultLine uses the measured set when the two disagree.

### 12.7 Enterprise requirements

- runs entirely inside the company's infrastructure with no hosted service and no telemetry;
- model weights, observations, and capsules never leave the company unless an explicit export or mirror is configured;
- per-field redaction for capsule export (for example camera frames or proprietary state);
- adapter API versioned with semantic versioning, independently of the capsule schema version;
- documentation and an example adapter for a non-LIBERO simulator and a non-SmolVLA policy, so the contracts are proven against more than one stack.

---

## 13. Storage model

Keep storage simple and local-first.

### SQLite

Use SQLite for:

- capsule IDs and status;
- provenance metadata;
- links between source rollout, reproductions, regression cases, repair runs, and policy versions;
- validation outcomes;
- artifact locations;
- resumable FaultLine-specific state.

Do not duplicate a team's own evaluation database. Store references to its evaluation ID and recording when possible.

### Parquet

Use Parquet for FaultLine-specific step data that must travel with a standalone capsule, such as aligned state/action comparison tables and divergence results.

### Media and large artifacts

Use normal files for rollout videos, observation snapshots, serialized simulator state, and other large binary evidence. Keep video only for failures and useful controls by default.

### Portable capsule export

A capsule export should be a self-describing directory or archive with a versioned manifest and referenced artifacts. It should not invent a new robot dataset format.

The reference repair data format is LeRobotDataset v3. Policy comparison uses FaultLine's paired statistics and can export a policy-diff-style per-episode JSONL file.

### File formats

- **Manifest:** JSON, validated against a published, versioned JSON Schema.
- **Step tables:** Parquet with declared Arrow schemas.
- **Arrays and simulator state:** safetensors or NumPy `.npz`.
- **Media:** MP4 and PNG.
- **Out-of-process adapter protocol:** deferred (section 12.3); the choice will be recorded as an architecture decision record.

### Safe loading

Capsules will be shared publicly, so a capsule is untrusted input. Loading, inspecting, or replaying a capsule must never execute code from it. Pickle, unsafe `torch.load`, and any other format that can execute code are forbidden inside capsules. FaultLine verifies manifest checksums before use and refuses capsules that reference artifacts outside their own directory.

---

## 14. W&B and MLOps integration

W&B should be a first-class integration, but never FaultLine's source of truth.

When a team's test loop already logs to W&B, FaultLine should attach to the same logical campaign through its evaluation ID rather than create duplicate runs.

Useful W&B information includes:

- campaign and policy identity;
- candidate and confirmed failure counts;
- reproduction levels;
- failure-rate estimates;
- divergence summaries;
- selected failure videos;
- repair-data lineage summaries;
- baseline versus repaired results;
- links or artifacts for promoted regression capsules.

Large raw simulator state does not need to be uploaded by default. A company can map FaultLine's artifact-storage interface to S3/GCS/internal object storage while keeping the same capsule IDs.

The tracking interface should remain backend-neutral so MLflow or an internal tracker can be added without changing core logic.

---

## 15. Repair workflow

Repair remains inside the project because it demonstrates the complete failure-to-fix loop and provides post-training engineering depth.

Repair has three steps: **prepare** the data, **hand off** to the team's trainer, and **verify** the checkpoint that comes back. FaultLine owns the first and last; the trainer owns the middle.

**Prepare**

1. select confirmed failure capsules for repair;
2. construct targeted training examples from conditions where valid data can be generated or replayed;
3. store explicit lineage from repair examples to source capsules;
4. write the dataset in the trainer's format (LeRobotDataset v3 for the reference backend);

**Hand off**

5. call the team's trainer through `RepairBackend` (LeRobot fine-tuning for the reference stack);
6. register the resulting checkpoint as a new policy version;

**Verify**

7. rerun baseline and repaired policies on matched capsules;
8. evaluate clean and held-out conditions;
9. report both policies side by side with FaultLine's paired statistics; the team decides, and `faultline accept` records it (ADR 0017).

The main engineering claim is not that FaultLine invents a better optimizer. It is that the complete evidence chain from failure to repair is preserved and testable.

### Where correct repair data comes from

A failed rollout shows what went wrong, not what should have happened, so it is never used directly as a demonstration. Failures without any perturbation also need nearby successful rollouts or new demonstrations. For perturbed failures, the source of valid repair data depends on the perturbation type:

| Perturbation type | Source of valid repair data |
| --- | --- |
| **Visual only** (camera pose, lighting, background, textures, sensor noise) | Re-render existing task demonstrations under the failing perturbation. Physics is unchanged, so the original demonstration actions remain correct. This covers the reference stack's perturbations. |
| **Physical** (object layout, object pose, robot initial state) | In order of preference: successful rollouts of the policy itself under nearby conditions (rejection sampling), a scripted or motion-planner expert where one exists, or teleoperated demonstrations. |
| **Language** (instruction paraphrases) | Existing demonstrations relabeled with the perturbed instruction. |

Each repair example records which source produced it. When no valid source exists, FaultLine reports that the capsule **needs demonstrations** instead of inventing training data. A team may also fix the policy its own way and use only the verify step.

### Preventing regressions and leakage

- **Data mixing:** repair data is mixed with a declared fraction of the original training data to limit forgetting; the ratio is recorded in the repair lineage.
- **Held-out split by region:** held-out perturbations are separated from repair perturbations by region of the perturbation space (for example disjoint camera-angle ranges), not by random sampling, so verification measures generalization rather than memorization.
- **Split before repair:** the repair, verification, and held-out capsule sets are fixed and recorded before any repair training starts, and cannot be changed afterwards.

---

## 16. Compute and Colab Pro strategy

The project must work primarily with intermittent single-GPU Colab Pro sessions.

This is the **development and reference-results** constraint, not a product limit. Companies run FaultLine on workstations and clusters; nothing in the design may assume a single GPU or a Colab filesystem. Colab simply proves the tool works under the tightest realistic budget.

### Resumability

Do not build a distributed work queue; a team's own test loop already schedules its campaigns.

FaultLine keeps its own operations idempotent and resumable. The reproduction experiment journals every finished episode and capsule, and `--resume` continues an interrupted run with the same settings. Later long-running commands should reuse that journal.

### GPU usage

Use the GPU for policy inference, rendering, and repair fine-tuning. Check that the simulator really renders on the GPU: Colab can fall back to CPU rendering silently.

### Persistent state

Keep active SQLite databases on the local Colab filesystem. Periodically copy committed capsule bundles and run metadata to persistent storage such as Google Drive, W&B Artifacts, or the Hugging Face Hub as appropriate.

Do not run a concurrently written SQLite database directly from Google Drive.

### Rollout budget

Broad campaigns use mostly one rollout per condition. Repeated policy reruns are reserved for candidate failures and regression verification.

Use adaptive stopping so obvious noise and obvious reproducible failures do not consume the same number of reruns.

### Shared budget manager

Discovery, validation, minimization, and verification all spend the same rollouts. A single budget manager allocates rollouts across them, persists its decisions, and uses deterministic seeds so an interrupted session resumes with the same allocation instead of re-spending budget. This applies to any compute environment, not only Colab.

### Video budget

Record or retain video for candidate failures, confirmed failures, minimized cases, selected controls, and before/after repair evidence. Do not retain every successful rollout video by default.

---

## 17. Roadmap

This is a dependency order, not a timeline.

### 1. Foundation (done)

Capture, capsule store, action replay, policy rerun, divergence, calibration, and the adapter check work on the toy MuJoCo stack. SmolVLA on LIBERO is connected through the public contracts, and the first headline experiment is published.

### 2. Connect (done)

The Level 1 recorder, a starter template (`faultline adapter new`), and a guide, now part of the [documentation](https://sabariiyyappan.github.io/FaultLine/docs/).

### 3. Prove it on a second stack (done)

Connect a different policy and a different simulator using only the public guide. Diffusion Policy on PushT was connected by an AI agent that had only the guide, the template, and public documentation; see `docs/results/pusht-diffusion.md`. The contracts needed no change. The test did find a bug in the adapter check, now fixed, and about a dozen guide, template, and message problems.

Still open: a real outside team connecting its own stack. An AI agent is only an approximation of that.

### 4. Prove it under drift (done: pass)

The do-or-die test (ADR 0010), with its protocol committed before any run in `docs/results/drift-bench-protocol.md`. Failures captured on PushT, SmolVLA with LIBERO, and ManiSkill3 on GPU physics were rerun after a change: other hardware, a library version, async model timing, and GPU physics. FaultLine was compared with a hand-built setup (seeds, noise seed, logged observations and actions, a per-step diff), and ten bugs with known causes were planted.

Result, in `docs/results/drift-bench.md`: **pass.** Under drift FaultLine reproduced or explained 71 of 72 failures, the hand-built setup 54 (+23.6 points, 20 needed). FaultLine named the cause of 9 of 10 planted bugs, the plain diff 3. The margin rests on counting explanations: on reproductions alone the gap is 16.7 points. Most of the gain comes from device changes, where a noise seed stops meaning the same numbers. FaultLine missed the one reset bug, because its restore overwrites what a faulty reset did.

Follow-ups from the result, in stage 5: a reset check, separate reporting of reproduced and explained failures, and failures other than timeouts on more than one task per stack.

### 5. Trust the failure (done)

Done: the reset check (ADR 0011). It compares a reset on a new scene with a reset after some steps and with the capsule's saved starting state, so a faulty reset is reported instead of masked by the restore. Comparing with the saved state alone would have missed the drift bench's bug. Reproduced, explained, and unexplained failures are reported separately.

Candidate failures are validated with fresh-noise reruns and exact tests (`faultline validate`, ADR 0012). On PushT without perturbations, two of three captured failures were rejected and one is flaky (`docs/results/pusht-validation.md`). Failures other than timeouts are detected and compared as such (ADR 0013): on two LIBERO tasks, dropped objects replayed exactly, but all three validated drops are flaky (`docs/results/libero-drops.md`).

`faultline minimize` removes and shrinks perturbations of a confirmed failure within a rerun budget and validates the result again, and `faultline promote` names it as a regression case (ADR 0014). A test on the toy stack reduces a failure with one real cause and one irrelevant perturbation to the real cause. This uses established minimization ideas and claims no novel algorithm. The first minimization on a real stack belongs to stage 6.

### 6. Fix it (done)

Built: `faultline repair` and `faultline verify` (ADR 0015), with LeRobot training for PushT. The first real repair is not verified (`docs/results/pusht-repair.md`): the promoted PushT failure fell from 33 to 12 of 40, but clean failures rose from 17 to 23, more than the rule allows. The second and last attempt, with longer training, passed the same rule (`docs/results/pusht-repair-2.md`): 33 to 11 of 40, with clean failures at 11 of 40 for both checkpoints. A control shows that FaultLine's data made the difference in this case (`docs/results/pusht-data-comparison.md`): in new scenes with the same loss of red, the policy trained on it failed 28 of 100 episodes, and one trained on the same amount of ordinary data 87.

Prepare repair data, hand it to a trainer (LeRobot first), and verify the new checkpoint against the baseline on the same capsules, clean tasks, and held-out conditions. Use FaultLine's paired statistics for the policy-level comparison. Whether a retrained policy is good enough is the team's decision, and good data does not guarantee a better policy, so this stage does not depend on our own training succeeding. The milestone is one complete, published story from failure to an honest side-by-side comparison, and a control that trains on the same amount of ordinary data, to show whether FaultLine's data makes the difference.

### 7. Keep it fixed (done)

Built: `faultline gate` (ADRs 0016 and 0017) and a GitHub Action. On PushT, the gate blocked the original checkpoint, whose failure came back in 10 of 10 reruns, and passed the repaired one, which failed 13 of 40 (`docs/results/pusht-gate.md`).

Promote confirmed capsules into named regression cases and gate releases on them with `faultline gate`, which takes in robogate's incident-to-gate flow (section 9).

### 8. Scale and share

Add failure discovery v1 (section 8), the synchronized viewer (section 24), trackers, and the Capsule Hub (section 21). Discovery follows repair because a team's normal tests already supply failures.

Add shared engine layers (section 12.2, ADR 0009) so that a new benchmark on a supported engine needs only its benchmark layer. Start by moving the MuJoCo code shared by the toy and LIBERO adapters into one layer; this small step can come earlier, at any stage. Then connect a second MuJoCo benchmark (robosuite or MuJoCo Playground) to show the layer saves work, before adding another engine.

### 9. Real robots

Record failures on hardware and measure how often they recur when the scene is staged again. FaultLine never claims exact replay there.

Schema stability, compatibility documentation, migrations, and small public fixtures are part of every stage.

---

## 18. Company workflow

FaultLine should fit between evaluation and training without forcing a robotics company to replace its existing stack.

A typical team workflow is:

- the team evaluates its policy with its own test loop, and the Level 1 recorder captures important failures as capsules;
- the team adds its policy and simulator adapters (Level 2) and checks them with `faultline adapter check`;
- engineers use action replay and the divergence report to debug a failure;
- policy reruns establish whether the failure is stable or stochastic;
- confirmed capsules are stored as regression assets;
- targeted repair data is exported in the format the team's trainer reads;
- the team's trainer produces a new checkpoint;
- FaultLine evaluates the new checkpoint on the same capsules;
- FaultLine's paired statistics give the before/after verdict;
- W&B or the company's MLOps platform stores the visible experiment history;
- promoted regression cases gate releases through `faultline gate`, or are exported to a company's own gate.

Each step is useful on its own. A team can stop after recording, after replay, or after verification.

---

## 19. OSS product requirements

The public project should behave like reusable engineering software rather than a paper repository.

Required qualities:

- stable, versioned capsule schema;
- stable, versioned adapter contracts with a conformance kit, so proprietary policies, simulators, robots, runners, and trainers integrate without forking FaultLine;
- immutable provenance where possible;
- explicit compatibility matrix for the reference stack (LeRobot, LIBERO, MuJoCo, and supported policies);
- clean errors when exact reproduction is impossible because required state was not captured;
- machine-readable reproduction and divergence reports;
- resumable/idempotent operations;
- local-first operation with optional W&B/Hugging Face integrations;
- no mandatory hosted service;
- small public fixtures that let contributors test the core without expensive GPU runs;
- upstream-first patches for missing OSS hooks;
- no permanent private forks of LeRobot or LIBERO;
- documented export formats (per-episode JSONL, W&B) for downstream tools;
- backward-compatible reading of older capsules whenever practical;
- a permissive license with an explicit patent grant (Apache-2.0) so companies can adopt and contribute without legal friction;
- a published semantic-versioning and deprecation policy for the capsule schema, adapter API, CLI, and Python API.

---

## 20. Company adoption

FaultLine succeeds only if robotics teams choose to run it on their own policies. The design targets the following adoption requirements.

- **Time to first capsule:** under 30 minutes from installation to a captured, replayable failure on the reference stack, tracked as a release metric. The time a new team needs to record its first failure, and then to pass the adapter check, using only the guide is measured too.
- **Two clean surfaces:** a CLI (`faultline capture`, `replay`, `rerun`, `diff`, `validate`, `promote`, `export`) and a stable Python API with the same capabilities. Every command emits machine-readable JSON reports.
- **Regression capsules in CI:** a reusable CI step (GitHub Action first, generic CLI for other systems) that reruns promoted regression capsules against every new checkpoint and fails the build when a previously fixed failure returns, the way unit tests guard code.
- **Bring your own stack:** proprietary policies, simulators, robots, runners, and trainers integrate through the recorder and adapter contracts (sections 10 and 12) with no fork and no data leaving the company.
- **Measured value:** beyond reproduction rate, FaultLine reports what teams care about: time from failure to diagnosis, regressions caught before release, and repairs verified without clean-task degradation.
- **Low overhead:** capture overhead and storage per capsule are measured and published per stack.

---

## 21. Community and research ecosystem

FaultLine should also make robot-learning research more reproducible. A capsule is a shareable, reproducible unit of robot failure, which the field does not currently have.

- **Capsule Hub:** confirmed capsules can be published as Hugging Face datasets with a **capsule card** (like a model card) stating the policy, failure mode, perturbation, reproduction level, and what could not be reproduced.
- **Failure and repair benchmark:** a curated, versioned set of confirmed capsules across policies. It measures robustness and repair ("fix these failures without degrading clean performance"), complementing success-rate benchmarks.
- **Reproducible failure claims in papers:** researchers attach capsules to claims such as "policy X fails under condition Y" so reviewers and readers can verify them. The repository provides `CITATION.cff` and a short guide for citing capsules.
- **Cross-policy failure studies:** the same capsule conditions run on different policies show which failures are shared across models (pointing to data or task design) and which are model-specific.
- **Open governance:** contributing guide, code of conduct, a lightweight RFC process for capsule-schema and adapter-API changes, an adapter registry, and "good first adapter" issues for new contributors.
- **Upstream-first as community contribution:** every reproducibility hook merged into LeRobot, LIBERO, or another open-source project improves the ecosystem even for people who never use FaultLine.

---

## 22. What success looks like

FaultLine is useful if it can prove the following end to end:

1. A SmolVLA/LIBERO failure that a seed alone does not reliably recreate can be captured as a capsule.
2. Action replay can determine whether the simulator/environment part of the failure was reconstructed faithfully.
3. Policy rerun can separately measure the failure rate under fresh policy stochasticity.
4. When reproduction differs, FaultLine can identify the first meaningful divergence rather than returning only a pass/fail result.
5. Capsules preserve the model, preprocessing, simulator, benchmark, reset, and runtime provenance needed to interpret the result.
6. A confirmed failure can be reduced and promoted to a reusable regression case.
7. Repair examples can be written in a standard format (LeRobotDataset v3 for the reference stack) rather than a proprietary one, and handed to a trainer FaultLine does not own.
8. A repaired checkpoint can be tested on the exact same capsule set as the baseline.
9. FaultLine's paired statistics establish whether the before/after change is real rather than stochastic noise.
10. W&B can show the experiment history without becoming the canonical FaultLine store.
11. Failure discovery finds more distinct, confirmed failure modes per rollout budget than uniform random perturbation sampling.
12. Interrupted Colab runs can continue without repeating committed evaluation work.
13. Another researcher or robotics team can load a published capsule and understand exactly what FaultLine could and could not reproduce.
14. A second, different policy and simulator connect using only the public guide and pass the conformance kit without changes to the FaultLine core.
15. A promoted regression capsule runs in CI and blocks a checkpoint that reintroduces a fixed failure.
16. A team can record a failure from its own test loop without giving FaultLine control of that loop.

The most important headline metric is the share of failures that FaultLine re-executes faithfully, or whose difference it correctly explains, **after something changed** (hardware, library versions, model timing, physics), compared with a hand-built setup that kept the seed, initial state, noise seed, and every action: what a team would otherwise build itself. Reproduced and explained failures are reported separately. It comes with the share of planted bugs whose layer FaultLine names correctly. The earlier comparison with seed-only reruns is kept, but it measures only the easy case.

### Headline metric protocol

The headline metric must survive scrutiny, so its protocol is fixed in advance:

- **Reproduced** means the same outcome **and** the same failure mode (same oracle and task phase), not merely "also failed".
- Every arm uses the same failures, hardware, and versions. Seed-only means restoring only what a typical evaluation saves (seed, task, initial-state ID, and perturbation).
- Seed-only and fresh-noise reruns use the same number of attempts per failure. Action replay and captured-noise reruns have no fresh randomness, so they run once.
- Each failure has its own policy noise seeds, shared by its seed-only and fresh-noise reruns. Those two arms are paired, so they are not independent evidence. The result of every attempt is recorded.
- Failures are drawn from two pools reported separately: failures found during ordinary clean evaluation, and failures found by discovery search. Search finds boundary conditions that are inherently near 50/50, which would otherwise exaggerate how badly seeds reproduce.
- Results are reported as rates with confidence intervals, together with the reproduction level reached by each capsule.

---

## 23. Reference OSS projects

Checked on 2026-12-20 from each project's repository and documentation. Stars are as shown that day.

| Project | Adoption | What it records | Re-executes a failure? | Locates the first divergence? | Checks that restore works? |
| --- | --- | --- | --- | --- | --- |
| [Inspect Robots](https://github.com/robocurve/inspect-robots) | 808★, active | Chunks, latencies, seeds, frames; schema-versioned; real robots | No (rescoring, Rerun playback) | No | No (static compatibility only) |
| [AllenAI vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness) | 691★, releases to v0.7 | Step rows in SQLite, config, versions | No | No | No |
| [Provael](https://github.com/provael/provael) | 8★, one maintainer | Env seed, applied policy seed, scene digest | No | No | No |
| [robogate / PhysicalAIInfra](https://github.com/davore/PhysicalAIInfra) | 0★, solo | Topic parquet, scenario hash | Open loop only, compares actions | No | No |
| [policy-diff](https://github.com/saksham18kukreja/policy-diff) | 0★, 5 commits | Episode success | No | No | No |
| [Rollout Doctor](https://github.com/VaishGajaraj/rollout-doctor) | 0★, 4 commits | Reads vla-eval recordings | No | No | No |

Also tracked: [Hugging Face LeRobot](https://github.com/huggingface/lerobot) (kept as a dependency), [VLARUX](https://github.com/vlarux/vlarux), [LIBERO-Plus](https://arxiv.org/abs/2510.13626), [LIBERO-PRO](https://arxiv.org/abs/2510.03827), [W&B](https://wandb.ai/), [Hugging Face Hub](https://huggingface.co/).

Pinned versions of dependencies FaultLine keeps are recorded in a compatibility matrix for published results.

---

## 24. Visual product and demo surface

FaultLine should be visually compelling because robot failures are inherently observable. The visual layer is not a separate marketing toy; it should render the same capsule evidence used for debugging and verification.

### Core visual demo

The public demo should communicate one complete story with minimal explanation:

1. a robot policy fails;
2. FaultLine captures the failure as a capsule;
3. a seed-only rerun does not faithfully reproduce it;
4. capsule replay reconstructs the failure more faithfully;
5. FaultLine identifies the first meaningful divergence;
6. the failure is repaired;
7. the baseline and repaired policies are shown on the same regression cases.

The launch video and website should prioritize synchronized robot footage over terminal output or generic dashboards.

### Synchronized replay viewer

A capsule viewer should support synchronized inspection of the original rollout, action replay, policy rerun, and repaired-policy rollout. A shared timeline should align video, robot state, actions, and the first detected divergence.

The viewer is useful engineering software: a capsule should be shareable as a compact robot-policy bug report that another engineer can inspect without rerunning the full campaign.

### Ghost trajectory overlay

The viewer should support a 3D trajectory overlay that compares the failed and repaired executions in the same scene. At minimum, show the end-effector path and key task-object motion for the baseline and repaired policy. The overlay should make the point of divergence visually obvious and remain tied to the recorded capsule data rather than inferred animation.

This is a priority demo feature because it makes policy behavior differences understandable immediately while also being useful for debugging.

### Regression wall

A later visual surface can show a grid of looping regression episodes and allow the viewer to switch between baseline and repaired policy versions. Previously failing cases should visibly change state only when the underlying verification result supports the change.

### Presentation rules

- Keep the simulation viewport primary and technical overlays secondary.
- Show exact provenance and statistical confidence in drill-down views, not as visual clutter in the hero demo.
- Never visually imply deterministic reproduction when FaultLine only achieved trajectory-level or statistical reproduction.
- Generate public demo media from real FaultLine artifacts and verified runs.
- Avoid building a large custom observability product when W&B, VLARUX, or another existing tool already provides the needed generic surface.

---

## 25. Parallel development contract

FaultLine is intended to be developed by multiple parallel coding agents. The repository must therefore make component ownership and shared contracts explicit so independent workstreams can merge cleanly.

### Source of truth

The repository, this plan, accepted design notes, schemas, and tests are the source of truth. Agent conversation history is not. Important decisions discovered in one workstream must be committed as a short design note, schema change, test, or documented interface before another workstream depends on them.

Architectural decisions are recorded as short architecture decision records (ADRs) in `docs/adr/`, each stating the context, the decision, the alternatives considered, and the consequences.

### Stable shared contracts

The highest-risk shared interfaces should be defined before many components are implemented in parallel:

- failure capsule manifest and schema versioning;
- adapter contracts, capability declarations, and the conformance kit;
- artifact identity and provenance rules;
- rollout/episode reference model;
- replay result and reproduction-level model;
- divergence report format;
- capsule identity and lifecycle state machine;
- regression-case representation;
- repair lineage representation;
- external integration boundaries for company test loops, LeRobot, W&B, and Hugging Face.

Agents may implement internals independently, but changes to these contracts require explicit review because they affect multiple subsystems.

### Recommended independent workstreams

The project can be split into the following relatively independent areas once the shared contracts are agreed:

- **Connecting stacks:** Level 1 recorder; policy, environment, oracle, failure-source, and repair-backend interfaces; conformance kit; starter template, guide, and one non-reference example adapter.
- **Reference stack:** maintain the LeRobot and LIBERO adapters and their capture/reset/noise hooks; upstream missing generic hooks where appropriate.
- **Capsule and storage:** manifest, provenance, artifact layout, SQLite metadata, portable export/import, schema migration.
- **Replay and divergence:** action replay, policy rerun, fidelity checks, step alignment, first-divergence localization.
- **Failure discovery:** typed perturbation space, space-filling and boundary sampling, quality-diversity archive, failure oracles, clustering, external failure-source ingestion.
- **Validation and minimization:** selective reruns, reproduction confidence, adaptive stopping, noise-aware shrinking.
- **Repair and verification:** repair-data preparation, trainer hand-off (LeRobot first), baseline control, paired statistics.
- **MLOps integrations:** W&B artifact/run linkage, Hugging Face publication, backend-neutral tracker interface.
- **Viewer and demo:** synchronized replay viewer, capsule inspection, ghost trajectory overlay, before/after regression visualization.
- **Developer experience and community:** CLI and Python API ergonomics, time-to-first-capsule, CI step, documentation, capsule cards, Capsule Hub publishing, contribution and RFC process.
- **Quality and compatibility:** fixtures, deterministic tests where possible, compatibility matrix, failure injection, regression tests for FaultLine itself.

### Merge discipline

Parallel workstreams should avoid editing the same central files unnecessarily. Each workstream should expose a small reviewed interface and test against fixtures rather than reaching into another component's internals.

A component should be merged only when it includes its acceptance evidence: tests, a reproducible fixture, or a real captured artifact demonstrating the behavior. After several branches merge, run the combined end-to-end capsule flow before starting another large fan-out.

### Coordination between agents

Use one coordinator session to maintain the current architectural state, dispatch bounded workstreams, review outputs, and propagate interface changes. Worker agents should not assume that another workspace has unmerged code. Dependencies between workstreams should be communicated through merged contracts, committed design notes, or explicit handoffs rather than informal assumptions.

When a worker discovers that an existing OSS project already implements a required capability, it should prefer integration or an upstream contribution and report that finding before implementing a duplicate subsystem.

---

## 26. Risks and open questions

These are the assumptions most likely to break the plan. Each should be resolved by an early experiment and recorded as an ADR.

- **LIBERO state restoration (resolved):** action replay is exact on the tasks tested. ADR 0006 lists the required state.
- **Drift bench effort:** connecting ManiSkill3 for GPU physics may take longer than its time box; if so, that condition is reported as not done rather than dropped silently.
- **Others add re-execution:** Inspect Robots or vla-eval could add replay and divergence diagnosis. FaultLine's answer is the measured restore check and published evidence, not a head start.
- **Taking in code:** copied code brings its bugs and its maintenance. Reimplement by default, and keep notices exact.
- **Adapter effort:** will teams write two adapters? The Level 1 recorder, the template, and the second-stack test exist to lower and measure that effort.
- **Engine layers:** how much of a benchmark adapter can a shared engine layer really cover (ADR 0009)? In LIBERO and PushT, the engine's own state was not the whole scene. Measure it when a second benchmark on the same engine is connected.
- **Value of replay alone:** saved seeds already reproduce many failures (section 2). Is exact replay enough to make a team adopt FaultLine before repair exists?
- **Closed simulators and policies:** how many company stacks can restore simulator state and accept policy noise? Those that cannot get a lower reproduction level (section 12.4).
- **Source of repair data:** for failures that are not visual, is there a valid source of correct examples, or do most end as "needs demonstrations"?
- **Capture overhead:** is capture cheap enough to leave on during large campaigns?
- **Repair strength:** is re-rendered-demonstration repair for visual perturbations strong enough to fix confirmed failures without degrading clean performance?
- **Compute budget:** how many rollouts can a single-GPU session afford, and is that enough for discovery plus validation to find distinct confirmed failures?
- **Reuse of robustness suites:** are LIBERO-Plus and LIBERO-PRO license-compatible and compatible with the pinned LeRobot/LIBERO versions?
- **Research claims:** the techniques cited in section 8 were selected from abstracts and summaries; claims must be verified against the full papers before they appear in published results.
