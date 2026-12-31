---
title: Python API
description: The classes you use to record failures and connect your own stack.
---

<!-- Written by scripts/docs_reference.py. Change the code, then run it again. -->

The classes you use to record failures and connect your own stack. FaultLine is an alpha: they may change before v1.0, and the [changelog](https://github.com/SabariIyyappan/FaultLine/blob/main/CHANGELOG.md) says how.

## Record

Save failures from a test loop you already have. Guide: [Record failures from your test loop](../../guides/record-failures/).

### `Recorder`

`from faultline import Recorder`

Turns failed episodes of an existing test loop into capsules.

Several episodes may be open at once, for example one per parallel environment.

```python
Recorder(
    store: str | Path,
    *,
    policy: PolicyIdentity,
    env: EnvIdentity,
    channels: Sequence[ChannelSpec] = (),
    oracles: Callable[[], Sequence[FailureOracle]] | None = None,
    eval_id: str | None = None,
    ring_chunks: int | None = None,
    persist_all: bool = False,
    strict: bool = False,
)
```

Record with identities only. Capsules can be inspected but not replayed.

`oracles` creates the failure rules for one episode; by default every unsuccessful
episode is a failure. `ring_chunks` keeps only the last N inferences in memory.
`persist_all` also saves successes. `strict` raises recording errors instead of
logging them, which is useful while setting up.

```python
Recorder.for_stack(
    stack: str | Stack,
    store: str | Path,
    *,
    oracles: Callable[[], Sequence[FailureOracle]] | None = None,
    eval_id: str | None = None,
    ring_chunks: int | None = None,
    persist_all: bool = False,
    strict: bool = False,
) -> Recorder
```

Record with the identities, recipe, and capabilities of an installed stack.

A capsule becomes replayable only as far as its own evidence allows: pass `snapshot` to
`episode`, and `noise` and `channels` while recording. Capabilities come from the
stack's last `faultline adapter check` in `store` if it still applies.

Pass a `Stack` you already built to avoid loading a model twice.

```python
episode(
    *,
    observation: Any = None,
    seed: int | None = None,
    initial_state_id: str | int | None = None,
    max_steps: int | None = None,
    episode_id: str | None = None,
    env: EnvIdentity | None = None,
    recipe: ConstructionRecipe | None = None,
    perturbation_point: PerturbationPoint | None = None,
    snapshot: SnapshotSource | None = None,
) -> EpisodeRecorder
```

Start recording one episode. Call it after the reset and before the first step.

`env` replaces the recorder's environment identity, for loops that cover several tasks.
`snapshot` is the simulator's full state, or a function returning it. Pass a function when
`ring_chunks` is set, because the state is then saved again at every inference.

### `EpisodeRecorder`

`from faultline.recorder import EpisodeRecorder`

Records one episode. Create it with `Recorder.episode`.

Use it as a context manager, or call `end` or `discard` yourself when several
episodes are open in one loop.

```python
inference(
    observation: Any,
    action_chunk: Any,
    *,
    noise: Any = None,
    channels: Mapping[str, Any] | None = None,
) -> None
```

The policy was given `observation` and predicted `action_chunk`.

`noise` is the exact random input the policy used, if the loop can see it.

```python
step(
    action: Any,
    observation: Any = None,
    *,
    reward: float | None = None,
    done: bool | None = None,
    channels: Mapping[str, Any] | None = None,
    perturbation_draws: Any = None,
) -> None
```

The environment executed `action` and returned `observation`.

`done` says whether the environment itself ended the episode at this step.

```python
end(success: bool, reason: str | None = None) -> LoadedCapsule | None
```

The episode finished. Returns the capsule if one was saved.

`reason` names how it ended, such as `"timeout"` or `"dropped_object"`, and becomes the
failure mode. For replays to match, use the words your environment adapter uses.

```python
discard() -> None
```

Stop recording without saving anything.

### `RecorderStats`

`from faultline.recorder import RecorderStats`

What happened to the episodes a recorder was told about.

| Field | Type | Meaning |
| --- | --- | --- |
| `started` | `int` |  |
| `finished` | `int` |  |
| `capsules` | `int` |  |
| `failed_to_record` | `int` | Episodes dropped because recording them raised an error. |
| `abandoned` | `int` | Episodes whose loop crashed or never called `end`. |

## Connect

What you write for your own policy and simulator. Guide: [Connect your stack](../../guides/connect-your-stack/).

### `Stack`

`from faultline.stacks import Stack`

A ready-to-run combination of environment, policy, and oracles.

| Field | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | The name used with `--stack`. |
| `env` | `EnvAdapter` | Your simulator. |
| `policy` | `PolicyAdapter` | Your model. |
| `oracles` | `list[FailureOracle]` | What counts as a failure. The first one that flags an episode names it. |
| `max_steps` | `int` | Step budget of an episode. |
| `initial_state_ids` | `Sequence[str]` | Fixed starting scenes, if your benchmark has them. |
| `demonstrations` | `Demonstrations \| None` | Recordings that `faultline repair prepare` turns into training data. |
| `repair` | `RepairBackend \| None` | Optional: how to start a trainer from `faultline repair train`. |

### `PolicyAdapter`

`from faultline.adapters import PolicyAdapter`

A policy that maps observations to action chunks.

```python
identity() -> PolicyIdentity
```

Which policy this is: checkpoint, version, device. Must not change between calls.

```python
capabilities() -> PolicyCapabilities
```

What the policy supports. `faultline adapter check` measures whether it is true.

```python
channels() -> Sequence[ChannelSpec]
```

Policy-side comparison channels emitted in `InferenceOutput.channels`.

```python
reset() -> None
```

Clear any per-episode internal state.

```python
sample_stochastic_input(rng: np.random.Generator) -> Array | None
```

Draw a fresh stochastic input, or `None` if the policy is deterministic.

```python
infer(observation: Observation, stochastic_input: Array | None) -> InferenceOutput
```

Predict an action chunk. If `stochastic_input` is given it must be used verbatim.

### `EnvAdapter`

`from faultline.adapters import EnvAdapter`

A simulator or robot environment.

```python
identity() -> EnvIdentity
```

Which benchmark, task, and versions these are. Must not change between calls.

```python
capabilities() -> EnvCapabilities
```

What the environment supports. `faultline adapter check` measures whether it is true.

```python
channels() -> Sequence[ChannelSpec]
```

Env-side comparison channels emitted in `StepOutput.channels`.

```python
perturbation_space() -> PerturbationSpace | None
```

The settings FaultLine may change, or `None` if there are none.

```python
recipe(point: PerturbationPoint | None) -> ConstructionRecipe
```

Construction recipe for the nominal scene with `point` applied.

```python
build(recipe: ConstructionRecipe) -> None
```

(Re)build the simulator model from `recipe`.

Must also work after `close`, which is how FaultLine asks for a new scene.

```python
reset(seed: int, initial_state_id: str | None = None) -> Observation
```

Start an episode. The same arguments must always give the same start.

```python
step(action: Array, perturbation_draws: Array | None = None) -> StepOutput
```

Advance one step. If `perturbation_draws` is given it must be used verbatim.

```python
snapshot() -> Snapshot
```

Full dynamic state. Only valid if `capabilities().snapshot_restore`.

```python
restore(snapshot: Snapshot) -> Observation
```

Restore a snapshot taken from a model built with the same recipe.

```python
close() -> None
```

Free the simulator. `build` must work again afterwards.

### `RandomPolicy`

`from faultline.placeholders import RandomPolicy`

Uniformly random actions, whatever the observation looks like.

Lets you check an environment adapter before the model is connected.

```python
RandomPolicy(low: Sequence[float], high: Sequence[float], repeat: int = 4)
```

`low` and `high` bound each action value. Each action is held for `repeat` steps.

## Prepare training data

Guide: [Prepare training data](../../guides/prepare-training-data/).

### `Demonstrations`

`from faultline.adapters import Demonstrations`

A team's recordings of the task done correctly, for training data.

FaultLine chooses which ones to copy and what to change. The stack knows how to read, change, and
write them, in whatever format its trainer uses.

| Field | Type | Meaning |
| --- | --- | --- |
| `source` | `str` | Where they come from, such as a dataset name or path. |
| `revision` | `str \| None` | The exact version of the source, if it has one. |

```python
count() -> int
```

How many demonstrations there are.

```python
write(copies: Sequence[DemoCopy], out_dir: Path) -> None
```

Write one training example per copy. The recorded actions must stay correct.

### `DemoCopy`

`from faultline.adapters import DemoCopy`

One example of training data: a demonstration, and the changes to make to it.

| Field | Type | Meaning |
| --- | --- | --- |
| `demo` | `int` | Which demonstration, from 0 to `count() - 1`. |
| `changes` | `Mapping[str, float \| int]` | Perturbation values, such as `{"light": 0.4}`. Empty for the unchanged original. |

### `RepairBackend`

`from faultline.adapters import RepairBackend`

Optional: starts a trainer for `faultline repair train`.

```python
train(plan: RepairPlan, data_dir: Path, out_dir: Path) -> Path
```

Train on data from `faultline repair prepare` and return the new checkpoint's directory.

## Name failures

Oracles decide what counts as a failure and what to call it.

### `FailureOracle`

`from faultline.adapters import FailureOracle`

Decides whether a rollout is a failure or an interesting event.

| Field | Type | Meaning |
| --- | --- | --- |
| `name` | `str` |  |

```python
reset() -> None
```

Forget the last episode.

```python
observe(step: int, output: StepOutput) -> None
```

Look at one step.

```python
verdict(success: bool, termination_reason: str) -> OracleVerdict | None
```

Decide at the end of the episode. `None` means nothing worth keeping.

### `OracleVerdict`

`from faultline.adapters import OracleVerdict`

An oracle's decision that a rollout is worth keeping.

| Field | Type | Meaning |
| --- | --- | --- |
| `oracle` | `str` |  |
| `failure_mode` | `str \| None` |  |
| `is_failure` | `bool` | False for interesting-but-successful rollouts such as near-misses. |

### `TaskOutcomeOracle`

`from faultline.oracles import TaskOutcomeOracle`

Flags every rollout that did not succeed; the failure mode is the termination reason.

### `NearMissOracle`

`from faultline.oracles import NearMissOracle`

Flags successes that only happened in the last `fraction` of the step budget.

```python
NearMissOracle(max_steps: int, fraction: float = 0.1)
```

### `DroppedObjectOracle`

`from faultline.oracles import DroppedObjectOracle`

Flags failed rollouts in which an object slipped from the gripper and fell.

`positions` maps a step to the position of every movable object, and `gripper` to the
gripper's position, both with height last. `opening` is the distance between the fingers: if
they opened, the object was let go, not dropped. All in meters.

```python
DroppedObjectOracle(
    positions: Callable[[StepOutput], Mapping[str, Array]],
    gripper: Callable[[StepOutput], Array],
    opening: Callable[[StepOutput], float],
    *,
    lift: float = 0.03,
    fall: float = 0.03,
    slip: float = 0.03,
    steady: float = 0.01,
    steady_steps: int = 5,
    reach: float = 0.2,
    window: int = 20,
    release: float = 0.008,
)
```

## Data your adapters pass

`Array` is a NumPy array. `Snapshot` is a dictionary of named arrays.

### `Observation`

`from faultline.adapters import Observation`

What the policy sees at one step.

| Field | Type | Meaning |
| --- | --- | --- |
| `arrays` | `Mapping[str, Array]` |  |
| `instruction` | `str \| None` |  |

### `InferenceOutput`

`from faultline.adapters import InferenceOutput`

Result of one policy inference call.

| Field | Type | Meaning |
| --- | --- | --- |
| `action_chunk` | `NDArray[np.floating[Any]]` | Shape `(chunk_size, action_dim)`. |
| `stochastic_input` | `Array \| None` | The stochastic input actually used (supplied or sampled). |
| `channels` | `Mapping[str, Array]` | Policy-side comparison channels, e.g. processed model input. |
| `arrival_delay_steps` | `int \| None` | Set by the rollout loop under async inference; policies leave it unset. |

### `StepOutput`

`from faultline.adapters import StepOutput`

Result of one environment step.

| Field | Type | Meaning |
| --- | --- | --- |
| `observation` | `Observation` |  |
| `channels` | `Mapping[str, Array]` | Env-side comparison channels after the step, e.g. robot and object state. |
| `done` | `bool` |  |
| `success` | `bool` |  |
| `reward` | `float \| None` |  |
| `perturbation_draws` | `Array \| None` | Random draws used by per-step perturbations during this step. |
| `info` | `Mapping[str, JsonValue]` |  |

## Descriptions of your stack

Small records that say what your policy and simulator are and can do.

### `PolicyIdentity`

`from faultline.schema import PolicyIdentity`

Everything needed to know which policy produced a rollout.

| Field | Meaning | Default |
| --- | --- | --- |
| `name` | Policy family or adapter name, e.g. 'smolvla'. | required |
| `checkpoint` | Checkpoint identifier, e.g. a Hub repo id or a path. | required |
| `content_hash` | Immutable content hash of the weights, when available. |  |
| `revision` | Immutable checkpoint revision. |  |
| `config` | Settings that change what the policy does. | empty |
| `processor_revision` | Revision or hash of preprocessing/normalization. |  |
| `action_chunk` | How many actions are predicted and executed at a time. |  |
| `versions` | Framework and library versions, e.g. lerobot, torch. | empty |
| `runtime` | Device, CUDA, and runtime details. | empty |

### `ActionChunkConfig`

`from faultline.schema import ActionChunkConfig`

How the policy groups actions into chunks.

| Field | Meaning | Default |
| --- | --- | --- |
| `chunk_size` | Number of actions predicted per inference. | required |
| `n_action_steps` | Number of predicted actions executed per chunk. | required |

### `EnvIdentity`

`from faultline.schema import EnvIdentity`

Everything needed to know which environment and task a rollout ran in.

| Field | Meaning | Default |
| --- | --- | --- |
| `benchmark` | Benchmark or simulator name. | required |
| `suite` | Group of tasks within the benchmark. |  |
| `task` | Task name. | required |
| `task_version` | Version of the task, if any. |  |
| `versions` | Simulator and benchmark versions, e.g. mujoco, libero. | empty |
| `image_digest` | Container image digest, if any. |  |
| `reset_mode` | For example 'hard' or 'soft'. |  |
| `initial_state_id` | Fixed starting scene, if any. |  |
| `env_seed` | Seed of the environment, if fixed. |  |

### `PolicyCapabilities`

`from faultline.schema import PolicyCapabilities`

| Field | Meaning | Default |
| --- | --- | --- |
| `stochastic_input_control` | Policy accepts an explicitly supplied stochastic input (e.g. action noise). | required |
| `deterministic_inference` | Same observation and stochastic input always give the same action chunk. | required |
| `exposes_model_input` | Processed model input is available for divergence analysis. | `False` |

### `EnvCapabilities`

`from faultline.schema import EnvCapabilities`

| Field | Meaning | Default |
| --- | --- | --- |
| `snapshot_restore` | Full dynamic state can be saved and restored. | required |
| `restageable_initial_condition` | The initial condition can be re-created (sim reset by id, physical re-staging). | required |
| `deterministic_physics` | Same state and action always give the same next state. | required |
| `build_time_perturbations` | Perturbations are applied when the scene is built. | `False` |
| `step_perturbations` | Perturbations draw random numbers during steps. | `False` |

### `ConstructionRecipe`

`from faultline.schema import ConstructionRecipe`

Everything needed to rebuild the same simulator model before loading any state.

A physics snapshot can only be loaded into an identical model, so the recipe is captured
separately from dynamic state.

| Field | Meaning | Default |
| --- | --- | --- |
| `builder` | Adapter-defined builder name, e.g. 'mujoco-toy/push'. | required |
| `builder_version` |  | required |
| `params` | Build-time parameters including every build-time perturbation. | empty |
| `model_hash` | SHA-256 of the built model description, e.g. the MJCF XML. |  |
| `asset_hashes` |  | empty |
| `render_backend` |  |  |
| `image_size` | (height, width). |  |

### `ChannelSpec`

`from faultline.schema import ChannelSpec`

One adapter-declared comparison channel, in causal order.

| Field | Meaning | Default |
| --- | --- | --- |
| `name` | Name used in the recorded channels. | required |
| `layer` | Causal layer; channels without one cannot be substituted. |  |
| `order` | Causal position; lower is earlier in the step. | required |
| `side` | 'env' or 'policy': which capture point produces it. | required |
| `units` | Unit of the values, for display. |  |
| `default_tolerance` | Largest difference that still counts as equal without a calibration. | required |
| `trajectory_tolerance` | If set, the channel defines the trajectory for the trajectory-replay level and must stay within this looser tolerance. |  |
| `description` |  |  |

### `PerturbationSpace`

`from faultline.schema import PerturbationSpace`

A named, versioned set of perturbation axes.

| Field | Meaning | Default |
| --- | --- | --- |
| `name` |  | required |
| `version` |  | required |
| `axes` |  | required |

### `PerturbationAxis`

`from faultline.schema import PerturbationAxis`

One bounded, typed dimension along which a scene can be perturbed.

| Field | Meaning | Default |
| --- | --- | --- |
| `name` | Name used with `--perturb`. | required |
| `kind` | Continuous, discrete (whole numbers), or categorical. | required |
| `units` | Unit of the value, for display. |  |
| `low` | Smallest value, for numbers. |  |
| `high` | Largest value, for numbers. |  |
| `choices` | Allowed values, for a categorical axis. |  |
| `nominal` | The value in the normal, unchanged scene. | required |
