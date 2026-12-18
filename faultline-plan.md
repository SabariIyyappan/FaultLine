# FaultLine Project Plan

## 1. What we are building

FaultLine is an open-source failure debugging and repair layer for learned robot policies.

Its core idea is simple: a robot failure should not disappear after one unlucky rollout. FaultLine captures the failure as a durable **failure capsule** containing the information needed to replay what happened, rerun the policy under the same conditions, find where reproduction diverges, turn confirmed failures into regression cases, and verify repairs.

The product loop is:

1. A policy fails during evaluation, perturbation testing, or a real robot run.
2. FaultLine captures the failure as a versioned capsule.
3. FaultLine replays the recorded actions to test whether the environment can reproduce the trajectory.
4. FaultLine reruns the policy from the captured condition to measure how often the failure happens again.
5. If reproduction differs, FaultLine locates the first divergence and identifies which layer changed.
6. A confirmed failure can be minimized and promoted into a regression case.
7. FaultLine builds targeted repair data and fine-tunes the policy through the existing LeRobot training stack.
8. The repaired policy is tested on the same capsules, clean tasks, and held-out conditions.
9. Existing comparison tools decide whether the improvement is real rather than noise.

**Product statement:** FaultLine captures robot-policy failures as replayable capsules, so teams can reproduce, diagnose, shrink, repair, and regression-test failures even when the original seed does not reproduce them.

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

---

## 3. Scope boundary

FaultLine should own only the layer that is missing from the existing ecosystem.

FaultLine owns:

- failure capsule identity and schema;
- adapter contracts and the capability model that let any policy, environment, runner, or trainer integrate;
- capture of robot/simulator/policy state needed for reproduction;
- action replay versus policy rerun;
- replay fidelity measurement;
- first-divergence localization;
- a default, budget-aware failure discovery engine and the contract for external failure sources;
- candidate-failure validation under policy stochasticity;
- noise-aware failure minimization;
- regression-case promotion and lineage;
- targeted repair-set construction;
- orchestration of repair fine-tuning;
- links between failure, repair data, repaired checkpoint, and verification results.

FaultLine should **not** rebuild:

- a VLA evaluation harness;
- simulator isolation and container management;
- a generic robot dataset format;
- a model training framework;
- policy-comparison statistics already available in OSS;
- a general MLOps platform;
- a video-review dashboard;
- a CI/release-gating product when an existing tool can consume FaultLine output.

---

## 4. Core architecture

FaultLine has six core subsystems.

### 4.1 Capture layer

The capture layer observes an existing rollout and creates a failure capsule when a failure or interesting event occurs.

It must capture enough information to answer two different questions later:

- Can we reconstruct the physical execution that happened?
- Can the policy be rerun from the same effective condition?

For the first supported stack, the capture layer integrates with SmolVLA and LIBERO through LeRobot and the vla-evaluation-harness rather than implementing its own evaluation loop.

#### Capture topology

vla-eval splits a rollout across two processes: a model server on the GPU host and a benchmark client in an isolated container, communicating over WebSocket. The model server may batch observations from several episodes into one forward pass. No single process sees everything a capsule needs, so capture happens at two points:

- **Environment-side capture** (inside the benchmark process): construction recipe, simulator state, robot/object state, observations, executed actions, outcome, and perturbation random draws.
- **Policy-side capture** (inside the model server): policy identity, processed model input, per-episode stochastic input extracted from batched inference, RNG state, predicted action chunks, and chunk boundaries.

Both sides emit records keyed by the same join key: evaluation ID, episode ID, step index, chunk index, and the runner's message sequence number. The capsule writer joins them and rejects a capsule whose two halves do not align, rather than silently producing a partial capsule. Batched inference must record per-episode slices of the stochastic input, not one tensor for the whole batch.

Policy-side capture requires a small hook in the model server. It should be designed as a generic, upstreamable vla-eval/LeRobot hook, not a FaultLine-only patch.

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
- **repaired / verified / regressed:** a repaired checkpoint exists, passes or fails verification on this case, or a later checkpoint fails it again;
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
- **Validation:** a candidate is validated when the lower bound of a confidence interval on its failure rate (Wilson by default) exceeds the reference rate by a declared margin. It is rejected when the upper bound falls below the margin, and marked flaky when the budget runs out first.
- **Adaptive stopping:** reruns use a sequential test with a declared error rate, so stopping early does not inflate false confirmations.
- **Many candidates:** discovery produces many candidates, so confirmations within a campaign are controlled for false discovery rate (Benjamini–Hochberg by default) and the campaign reports how many confirmations are expected to be false.
- **Minimization:** each shrinking step is a new test, so minimization runs under a fixed per-capsule error and rollout budget, and a minimized capsule must be re-validated independently before it is promoted.

Statistics come from mature libraries and from policy-diff where its methods apply; FaultLine does not implement custom significance math.

### 4.6 Repair and verification layer

FaultLine converts confirmed failures into targeted repair examples, stores the lineage from each example back to its capsule, and invokes the normal LeRobot fine-tuning path.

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
- LeRobot revision;
- PyTorch/CUDA/runtime information needed to interpret reproduction results.

### 5.2 Environment identity

- benchmark, suite, task, and task version;
- LIBERO revision;
- MuJoCo version;
- vla-eval version and benchmark container image digest when vla-eval is used;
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

The first LIBERO prototype must experimentally determine which fields are actually required. FaultLine should not claim complete restoration until replay tests prove it.

### 5.4 Stochastic policy state

SmolVLA accepts an explicit noise tensor during action sampling. FaultLine should use that mechanism instead of trying to infer the noise later.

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

## 7. First supported workflow

The reference workflow stays intentionally narrow. Each component below is the first reference adapter behind the contracts in section 12, not a hard dependency of the core.

- **Policy:** SmolVLA.
- **Environment:** LIBERO.
- **Policy/runtime library:** LeRobot.
- **Evaluation execution:** vla-evaluation-harness where its execution model fits the capture path.
- **Perturbations:** camera pose, lighting, and observation noise, expressed in the typed perturbation space of section 8.
- **Failure discovery:** two-stage search from section 8 (space-filling sweep, then boundary and diversity refinement).
- **Repair:** LoRA/parameter-efficient fine-tuning through the existing LeRobot training path.
- **Dataset format:** LeRobotDataset v3.
- **Local metadata:** SQLite.
- **Large tabular data:** Parquet.
- **Video:** MP4, selectively captured.
- **Remote experiment tracking:** W&B.
- **Model/dataset distribution:** Hugging Face Hub.

Search is not the product: reproducibility is. FaultLine still needs a solid, budget-aware default for finding failures, described in section 8, and other tools may also produce failures that FaultLine captures.

---

## 8. Failure discovery

Failure discovery is a pluggable subsystem behind the FailureSource contract (section 12). FaultLine ships a strong default discovery engine grounded in established techniques, but it does not compete with dedicated red-teaming or release-gating tools; it ingests their findings as candidate capsules.

Discovery is deliberately bounded. Capture, action replay, policy rerun, and divergence (implementation steps A–D) come first and are the product; discovery v1 exists to feed them a steady supply of distinct failures and must not grow into a general search platform.

### 8.1 Typed perturbation space

All discovery, minimization, and repair operate over one typed, bounded, versioned perturbation space. Each axis has a name, type (continuous, discrete, categorical), units, bounds, and a nominal value. The space definition and the sampled point are stored in every capsule.

FaultLine should reuse existing robustness-suite axes and generators rather than invent its own. LIBERO-Plus covers object layout, camera viewpoint, robot initial state, language, lighting, background, and sensor noise. LIBERO-PRO covers objects, initial states, instructions, and environments. Their licenses and compatibility with the pinned LeRobot/LIBERO versions must be confirmed before adoption. The first workflow starts with camera pose, lighting, and observation noise.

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

The same FailureSource contract ingests candidates from Provael red-teaming findings, LIBERO-Plus/LIBERO-PRO runs, real-robot logs, user bug reports, and company scenario generators. All sources flow into the same validation path.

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

## 9. OSS reuse strategy

The rule is **integrate first, upstream missing hooks second, implement locally only when the capability truly does not exist.**

| Existing project | What FaultLine should use directly | What FaultLine should not copy |
| --- | --- | --- |
| **AllenAI vla-evaluation-harness** | benchmark containers, LeRobot model serving, LIBERO execution, SQLite recordings, episode sharding, resumable work, watchdog behavior, CPU rendering, W&B/Trackio integration, Python evaluation API | worker queues, benchmark abstraction, container runtime, generic recording infrastructure |
| **Hugging Face LeRobot** | SmolVLA implementation, explicit SmolVLA noise input, LIBERO environment, policy/preprocessing stack, LeRobotDataset v3, training/fine-tuning, model and dataset conventions | policy framework, generic trainer, robot drivers, dataset format |
| **policy-diff** | open per-episode log format, paired comparison by initial state/seed, Wilson intervals, exact tests/FDR, W&B import/export; FaultLine should export compatible runs or invoke it for baseline-vs-candidate verdicts | a second policy regression statistics engine |
| **Rollout Doctor** | diagnostics on vla-eval SQLite recordings, provenance/integrity reports, infrastructure-error separation, reproducibility warnings | another general evaluation report generator |
| **Provael** | optional source of bounded adversarial/attack findings and control-aware results; future adapter can ingest a Provael finding as a FaultLine candidate capsule | security attack catalogue, compliance reporting, attestation pipeline |
| **robogate / PhysicalAIInfra** | optional downstream export for promoted regression scenarios and CI/release gating | another release-gate system |
| **VLARUX** | optional human review of recordings/video where manual triage is useful | a custom video-review web UI |
| **W&B** | run dashboards, tables, videos, artifact collaboration, comparison visibility | experiment tracking platform |
| **Hugging Face Hub** | pinned public/private checkpoints and LeRobot datasets | model/dataset registry |

### Upstream-first engineering

If FaultLine needs simulator snapshot/restore state, model noise hooks, or recording fields that LeRobot/vla-eval do not currently expose cleanly, the preferred path is:

1. prove the missing hook with a small local patch;
2. design the narrowest reusable interface;
3. submit it upstream to LeRobot, LIBERO, or vla-eval;
4. keep only a compatibility shim in FaultLine until the upstream change is available.

Avoid a permanent private fork. Upstream contributions are both better engineering and stronger OSS signal.

---

## 10. How FaultLine uses vla-eval

vla-eval is the default execution substrate, not a dependency to rewrite.

FaultLine should reuse its current capabilities:

- pinned benchmark environments;
- LeRobot policy serving;
- LIBERO integration;
- episode sharding and shared work queue;
- rerunning unfinished work under the same evaluation ID;
- SQLite per-step/per-episode recording;
- W&B/Trackio mirroring;
- CPU rendering to preserve GPU capacity for the policy;
- Python API for evaluation during training.

FaultLine adds capture hooks and capsule semantics around the rollout, on both sides of vla-eval's model-server/benchmark split (see Capture topology in section 4.1).

Where low-level LIBERO state cannot be accessed through the existing vla-eval interface, the change should be implemented as a small benchmark-side instrumentation hook and proposed upstream rather than by creating a separate FaultLine evaluator.

---

## 11. How FaultLine uses LeRobot

LeRobot is the policy, data, and training substrate.

FaultLine should rely on LeRobot for:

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

FaultLine must be usable by robotics companies with proprietary policies, simulators, benchmarks, robots, runners, and trainers. SmolVLA, LIBERO, LeRobot, and vla-eval are the **first reference adapters**, not assumptions baked into the core.

FaultLine is not a thin wrapper around one stack. Its value lives in the stack-agnostic core: capsule schema, provenance, replay versus rerun semantics, divergence localization, validation, minimization, regression promotion, and repair lineage. Adapters are thin translations between that core and a specific stack.

### 12.1 Core rule

The FaultLine core never imports SmolVLA, LIBERO, LeRobot, vla-eval, W&B, or any other integration directly. Integrations live in separately versioned adapter packages. First-party adapters receive no private APIs: a company adapter written against the public contracts gets exactly the same features, gated only by what its stack can actually do.

### 12.2 Adapter types

- **PolicyAdapter:** policy identity (model, checkpoint content hash, config, processor revision); episode reset; inference from an observation with an optional supplied stochastic input, returning the predicted action chunk plus an inference record (stochastic input used, RNG state, chunk boundaries); declared capabilities.
- **EnvAdapter:** environment identity (benchmark, task, versions, image digest); reset to a declared initial condition; step; observe; outcome; optional state snapshot and restore; optional application of a typed perturbation; declared comparison channels for divergence.
- **RunnerAdapter:** integration with an existing evaluation runner through rollout lifecycle callbacks (episode start, step, episode end) so FaultLine captures without owning the loop. vla-eval is the first runner adapter. A minimal reference loop exists only for stacks without a runner; it is not an evaluation harness.
- **FailureSource:** anything that produces candidate failures (FaultLine's own discovery search, external red-teaming or robustness tools, real-robot logs, user bug reports).
- **FailureOracle:** decides whether a rollout is a failure or an interesting event. Benchmark task success is the default; companies add their own predicates.
- **RepairBackend:** exports repair data and triggers training. LeRobotDataset v3 plus LeRobot fine-tuning is the default; a company trainer or data pipeline plugs in through the same contract.
- **ArtifactStore** and **Tracker:** backend-neutral storage (local, S3, GCS, internal) and experiment tracking (W&B, MLflow, internal).

### 12.3 Out-of-process and language-neutral adapters

Many company stacks are not Python, run on separate machines, or must keep model weights inside a restricted environment. FaultLine therefore supports adapters running out of process behind a small, versioned, language-neutral protocol, in addition to in-process Python adapters. A company can expose its policy server, simulator, or robot controller (for example C++, ROS 2, or an internal inference service) without moving code or weights into FaultLine.

### 12.4 Capability model

Adapters declare capabilities. FaultLine enables features and caps the achievable reproduction level based on them, instead of failing or overclaiming.

| Capability available | FaultLine features enabled | Best achievable reproduction level |
| --- | --- | --- |
| Simulator snapshot/restore **and** supplied policy stochastic input | Action replay, exact policy reconstruction, policy rerun, full divergence | Exact execution replay |
| Simulator snapshot/restore, no stochastic-input control | Action replay, policy rerun, divergence up to the policy boundary | Trajectory replay |
| No snapshot/restore, re-stageable initial condition (sim reset by ID, physical re-staging) | Policy rerun, validation, minimization | Statistical reproduction |
| Logging only (for example a field robot) | Capture, provenance, evidence inspection, divergence against logged channels | Not reproduced, with explicit evidence of what is missing |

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

Do not duplicate vla-eval's full recording database. Store references to its evaluation ID and recording when possible.

### Parquet

Use Parquet for FaultLine-specific step data that is not already retained by vla-eval or that must travel with a standalone capsule, such as aligned state/action comparison tables and divergence results.

### Media and large artifacts

Use normal files for rollout videos, observation snapshots, serialized simulator state, and other large binary evidence. Keep video only for failures and useful controls by default.

### Portable capsule export

A capsule export should be a self-describing directory or archive with a versioned manifest and referenced artifacts. It should not invent a new robot dataset format.

Repair data remains LeRobotDataset v3. Policy comparison remains policy-diff-compatible. Campaign execution remains vla-eval-compatible.

### File formats

- **Manifest:** JSON, validated against a published, versioned JSON Schema.
- **Step tables:** Parquet with declared Arrow schemas.
- **Arrays and simulator state:** safetensors or NumPy `.npz`.
- **Media:** MP4 and PNG.
- **Out-of-process adapter protocol:** a versioned, language-neutral RPC protocol (gRPC with protobuf is the leading candidate; the choice is recorded as an architecture decision record).

### Safe loading

Capsules will be shared publicly, so a capsule is untrusted input. Loading, inspecting, or replaying a capsule must never execute code from it. Pickle, unsafe `torch.load`, and any other format that can execute code are forbidden inside capsules. FaultLine verifies manifest checksums before use and refuses capsules that reference artifacts outside their own directory.

---

## 14. W&B and MLOps integration

W&B should be a first-class integration, but never FaultLine's source of truth.

Because vla-eval already supports W&B and uses a stable evaluation ID, FaultLine should attach to the same logical campaign rather than create duplicate execution runs.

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

FaultLine should:

1. select confirmed failure capsules for repair;
2. construct targeted training examples from conditions where valid data can be generated or replayed;
3. store explicit lineage from repair examples to source capsules;
4. create a valid LeRobotDataset v3 dataset;
5. invoke the standard LeRobot fine-tuning path rather than implement a trainer;
6. register the resulting checkpoint as a new policy version;
7. rerun baseline and repaired policies on matched capsules;
8. evaluate clean and held-out conditions;
9. export policy-diff-compatible results for the statistical verdict.

The main engineering claim is not that FaultLine invents a better optimizer. It is that the complete evidence chain from failure to repair is preserved and testable.

### Where correct repair data comes from

A failed rollout shows what went wrong, not what should have happened, so it is never used directly as a demonstration. The source of valid repair data depends on the perturbation type:

| Perturbation type | Source of valid repair data |
| --- | --- |
| **Visual only** (camera pose, lighting, background, textures, sensor noise) | Re-render existing task demonstrations under the failing perturbation. Physics is unchanged, so the original demonstration actions remain correct. This covers the entire first-workflow perturbation set. |
| **Physical** (object layout, object pose, robot initial state) | In order of preference: successful rollouts of the policy itself under nearby conditions (rejection sampling), a scripted or motion-planner expert where one exists, or teleoperated demonstrations. |
| **Language** (instruction paraphrases) | Existing demonstrations relabeled with the perturbed instruction. |

Each repair example records which source produced it.

### Preventing regressions and leakage

- **Data mixing:** repair data is mixed with a declared fraction of the original training data to limit forgetting; the ratio is recorded in the repair lineage.
- **Held-out split by region:** held-out perturbations are separated from repair perturbations by region of the perturbation space (for example disjoint camera-angle ranges), not by random sampling, so verification measures generalization rather than memorization.
- **Split before repair:** the repair, verification, and held-out capsule sets are fixed and recorded before any repair training starts, and cannot be changed afterwards.

---

## 16. Compute and Colab Pro strategy

The project must work primarily with intermittent single-GPU Colab Pro sessions.

This is the **development and reference-results** constraint, not a product limit. Companies run FaultLine on workstations and clusters; nothing in the design may assume a single GPU or a Colab filesystem. Colab simply proves the tool works under the tightest realistic budget.

### Use existing resumability

Do not build a second distributed work queue. Reuse vla-eval's evaluation IDs, SQLite recording, sharding, requeue behavior, and resume semantics when running campaigns.

FaultLine only needs to make its capsule creation and reproduction operations idempotent so an interrupted session can resume from persisted capsule state.

### GPU usage

Reserve the GPU primarily for SmolVLA inference and repair fine-tuning. Use vla-eval's CPU rendering path for LIBERO where practical.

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

## 17. Core implementation order

This is a dependency order, not a timeline.

### A. Capsule capture proof

Capture one SmolVLA failure on LIBERO with enough policy, environment, stochastic, and version state to create a capsule.

Measure how much better the capsule reproduces the failure than a seed-only rerun. This is the first headline engineering result.

### B. Action replay

Restore the captured scene and replay recorded actions. Measure trajectory and outcome fidelity.

This validates environment-state capture independently of policy randomness.

### C. Policy rerun

Restore the same capsule and let SmolVLA act again with either captured noise or fresh noise.

This separates exact execution reconstruction from statistical policy reproduction.

### D. Divergence finder

Compare original and replayed executions step by step and identify the first divergent layer: state, observation, policy input, policy noise, predicted action, executed action, or simulator transition.

### E. Failure discovery v1

Add the typed perturbation space, Latin Hypercube sweep, boundary sampling, a small MAP-Elites archive, extended failure oracles, and failure-mode clustering from section 8. Measure distinct confirmed failure modes found per rollout budget.

### F. Capsule validation

Add selective repeated reruns and confidence-aware confirmation of candidate failures.

### G. Minimization

Reduce perturbations while revalidating failure probability. Use established flaky-test/minimization ideas rather than claiming a novel algorithm unless evidence later supports one.

### H. Regression promotion

Promote confirmed capsules into named regression cases and export compatible run data to policy-diff and, optionally, robogate.

### I. Repair

Build targeted LeRobotDataset v3 repair data, fine-tune SmolVLA through LeRobot, and link the resulting checkpoint back to the source capsules.

### J. Verification

Run baseline and repaired policies against identical capsule sets, clean tasks, and held-out conditions. Use policy-diff for the policy-level statistical comparison.

### K. OSS hardening

Stabilize the capsule schema, document compatibility, add migration support, provide small reproducible fixtures, and upstream any generally useful LeRobot/vla-eval hooks instead of keeping them private.

---

## 18. Company workflow

FaultLine should fit between evaluation and training without forcing a robotics company to replace its existing stack.

A typical team workflow is:

- the team evaluates a policy using vla-eval, LeRobot, or its own compatible runner;
- FaultLine captures important failures as capsules;
- engineers use action replay and the divergence report to debug the failure;
- policy reruns establish whether the failure is stable or stochastic;
- confirmed capsules are stored as regression assets;
- targeted repair data is exported through LeRobotDataset or the team's normal data path;
- the team's standard trainer or LeRobot produces a new checkpoint;
- FaultLine evaluates the new checkpoint on the same capsules;
- policy-diff provides the statistical before/after verdict;
- W&B or the company's MLOps platform stores the visible experiment history;
- promoted regression cases can feed an existing CI/release gate such as robogate or a company-internal gate.

FaultLine adds value even if the company uses only the capsule, replay, and divergence pieces.

---

## 19. OSS product requirements

The public project should behave like reusable engineering software rather than a paper repository.

Required qualities:

- stable, versioned capsule schema;
- stable, versioned adapter contracts with a conformance kit, so proprietary policies, simulators, robots, runners, and trainers integrate without forking FaultLine;
- immutable provenance where possible;
- explicit compatibility matrix for LeRobot, LIBERO, vla-eval, MuJoCo, and supported policies;
- clean errors when exact reproduction is impossible because required state was not captured;
- machine-readable reproduction and divergence reports;
- resumable/idempotent operations;
- local-first operation with optional W&B/Hugging Face integrations;
- no mandatory hosted service;
- small public fixtures that let contributors test the core without expensive GPU runs;
- upstream-first patches for missing OSS hooks;
- no permanent private forks of LeRobot, LIBERO, or vla-eval;
- documented export paths to policy-diff and other downstream tools;
- backward-compatible reading of older capsules whenever practical;
- a permissive license with an explicit patent grant (Apache-2.0) so companies can adopt and contribute without legal friction;
- a published semantic-versioning and deprecation policy for the capsule schema, adapter API, CLI, and Python API.

---

## 20. Company adoption

FaultLine succeeds only if robotics teams choose to run it on their own policies. The design targets the following adoption requirements.

- **Time to first capsule:** under 30 minutes from installation to a captured, replayable failure on the reference stack, tracked as a release metric.
- **Two clean surfaces:** a CLI (`faultline capture`, `replay`, `rerun`, `diff`, `validate`, `promote`, `export`) and a stable Python API with the same capabilities. Every command emits machine-readable JSON reports.
- **Regression capsules in CI:** a reusable CI step (GitHub Action first, generic CLI for other systems) that reruns promoted regression capsules against every new checkpoint and fails the build when a previously fixed failure returns, the way unit tests guard code.
- **Bring your own stack:** proprietary policies, simulators, robots, runners, and trainers integrate through the adapter contracts (section 12) with no fork and no data leaving the company.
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
- **Upstream-first as community contribution:** every reproducibility hook merged into LeRobot, LIBERO, or vla-eval improves the ecosystem even for people who never use FaultLine.

---

## 22. What success looks like

FaultLine is useful if it can prove the following end to end:

1. A SmolVLA/LIBERO failure that a seed alone does not reliably recreate can be captured as a capsule.
2. Action replay can determine whether the simulator/environment part of the failure was reconstructed faithfully.
3. Policy rerun can separately measure the failure rate under fresh policy stochasticity.
4. When reproduction differs, FaultLine can identify the first meaningful divergence rather than returning only a pass/fail result.
5. Capsules preserve the model, preprocessing, simulator, benchmark, reset, and runtime provenance needed to interpret the result.
6. A confirmed failure can be reduced and promoted to a reusable regression case.
7. Repair examples can be represented as standard LeRobotDataset v3 data rather than a proprietary format.
8. A repaired checkpoint can be tested on the exact same capsule set as the baseline.
9. policy-diff-compatible results can establish whether the before/after change is real rather than stochastic noise.
10. W&B can show the experiment history without becoming the canonical FaultLine store.
11. Failure discovery finds more distinct, confirmed failure modes per rollout budget than uniform random perturbation sampling.
12. Interrupted Colab runs can continue without repeating committed evaluation work.
13. Another researcher or robotics team can load a published capsule and understand exactly what FaultLine could and could not reproduce.
14. A stack other than SmolVLA/LIBERO integrates through the public adapter contracts and passes the conformance kit without changes to the FaultLine core.
15. A promoted regression capsule runs in CI and blocks a checkpoint that reintroduces a fixed failure.

The most important headline metric is **capsule reproduction rate versus seed-only reproduction rate**, with separate reporting for action replay and policy rerun.

### Headline metric protocol

The headline metric must survive scrutiny, so its protocol is fixed in advance:

- **Reproduced** means the same outcome **and** the same failure mode (same oracle and task phase), not merely "also failed".
- Both arms use the same failures, the same number of attempts per failure, and the same hardware and versions; seed-only means restoring only what a typical evaluation saves (seed, task, initial-state ID).
- Failures are drawn from two pools reported separately: failures found during ordinary clean evaluation, and failures found by discovery search. Search finds boundary conditions that are inherently near 50/50, which would otherwise exaggerate how badly seeds reproduce.
- Results are reported as rates with confidence intervals, together with the reproduction level reached by each capsule.

---

## 23. Reference OSS projects

FaultLine should track these projects closely and prefer compatibility or upstream contribution over duplication:

- AllenAI vla-evaluation-harness — https://github.com/allenai/vla-evaluation-harness
- Hugging Face LeRobot — https://github.com/huggingface/lerobot
- policy-diff — https://github.com/saksham18kukreja/policy-diff
- Rollout Doctor — https://github.com/VaishGajaraj/rollout-doctor
- Provael — https://github.com/provael/provael
- robogate / PhysicalAIInfra — https://github.com/davore/PhysicalAIInfra
- VLARUX — https://github.com/vlarux/vlarux
- LIBERO-Plus — https://arxiv.org/abs/2510.13626
- LIBERO-PRO — https://arxiv.org/abs/2510.03827
- Weights & Biases — https://wandb.ai/
- Hugging Face Hub — https://huggingface.co/

The code and behavior of these dependencies should be treated as versioned external contracts. FaultLine should pin known-good versions for published results and maintain a compatibility matrix rather than copying their implementation into the repository.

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
- external integration boundaries for LeRobot, vla-eval, policy-diff, W&B, and Hugging Face.

Agents may implement internals independently, but changes to these contracts require explicit review because they affect multiple subsystems.

### Recommended independent workstreams

The project can be split into the following relatively independent areas once the shared contracts are agreed:

- **Adapter contracts:** policy, environment, runner, oracle, failure-source, and repair-backend interfaces; out-of-process protocol; conformance kit; one non-reference example adapter.
- **OSS integration:** study and adapt LeRobot, LIBERO, and vla-eval capture/reset/noise hooks; upstream missing generic hooks where appropriate.
- **Capsule and storage:** manifest, provenance, artifact layout, SQLite metadata, portable export/import, schema migration.
- **Replay and divergence:** action replay, policy rerun, fidelity checks, step alignment, first-divergence localization.
- **Failure discovery:** typed perturbation space, space-filling and boundary sampling, quality-diversity archive, failure oracles, clustering, external failure-source ingestion.
- **Validation and minimization:** selective reruns, reproduction confidence, adaptive stopping, noise-aware shrinking.
- **Repair and verification:** LeRobotDataset repair export, LeRobot fine-tuning orchestration, baseline control, policy-diff integration.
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

- **LIBERO state restoration:** can the full effective scene (construction recipe plus dynamic state) actually be restored so that action replay matches within calibrated tolerances? Step A/B experiments decide this.
- **Upstream hooks:** will LeRobot and vla-eval accept the model-server capture hook and explicit noise input as generic interfaces? If not, the compatibility shim must stay small and well-isolated.
- **Batched inference:** can per-episode stochastic input be extracted cleanly from batched model-server inference without changing results?
- **Capture overhead:** is two-sided capture cheap enough to leave on during large campaigns?
- **Repair strength:** is re-rendered-demonstration repair for visual perturbations strong enough to fix confirmed failures without degrading clean performance?
- **Compute budget:** how many rollouts can a single-GPU session afford, and is that enough for discovery plus validation to find distinct confirmed failures?
- **Reuse of robustness suites:** are LIBERO-Plus and LIBERO-PRO license-compatible and compatible with the pinned LeRobot/LIBERO versions?
- **Research claims:** the techniques cited in section 8 were selected from abstracts and summaries; claims must be verified against the full papers before they appear in published results.
