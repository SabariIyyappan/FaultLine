# Connect your own stack

This guide connects your policy and your simulator to FaultLine. You keep your model, benchmark, and
test loop. Follow it in order; each step is useful on its own.

| After step | You can |
| --- | --- |
| [1. Record](#1-record-a-first-failure) | Save every failed episode with its evidence and inspect it |
| [2. Write the adapters](#2-write-the-two-adapters) | Let FaultLine run your stack |
| [3. Check them](#3-check-what-your-stack-supports) | Know what your stack really supports |
| [4. Replay and rerun](#4-replay-and-rerun) | Reproduce failures and find where a replay differs |

Install FaultLine into the Python environment your tests already use:

```bash
pip install "faultline @ git+https://github.com/SabariIyyappan/FaultLine#subdirectory=packages/faultline"
```

Everything stays on your machine. FaultLine has no server and sends nothing.

## 1. Record a first failure

Add a recorder to the loop you already have. It needs four calls: when an episode starts, when the
policy predicts actions, after each environment step, and when the episode ends.

<!-- example: single-loop -->
```python
from collections import deque

from faultline import Recorder
from faultline.schema import EnvIdentity, PolicyIdentity

recorder = Recorder(
    "faultline-store",
    policy=PolicyIdentity(name="my-policy", checkpoint="checkpoints/step-40000"),
    env=EnvIdentity(benchmark="my-benchmark", task="pick-cube"),
)

for seed in range(20):
    obs, info = env.reset(seed=seed)
    plan = deque()
    with recorder.episode(observation=obs, seed=seed, max_steps=MAX_STEPS) as episode:
        for _ in range(MAX_STEPS):
            if not plan:
                chunk = policy.infer(obs)  # shape (actions, action_dim)
                episode.inference(obs, chunk)
                plan.extend(chunk[:5])
            action = plan.popleft()
            obs, reward, terminated, truncated, info = env.step(action)
            episode.step(action, obs, reward=reward, done=terminated)
            if terminated:
                break
        episode.end(success=info["is_success"])

print(recorder.stats)
```

Each failed episode is now a **capsule**: a folder with the observations, actions, outcome, and
versions. Look at them:

```bash
faultline list --store faultline-store
faultline show <capsule> --store faultline-store
```

Good to know:

- Observations may be an array or a (nested) dictionary of arrays, numbers, and text.
- You may execute any number of actions per prediction, and step the simulator before the first one.
- If your policy hands out one action at a time, record each call as a prediction of one action:
  `episode.inference(obs, action)`.
- Leave out `seed` or `max_steps` if your loop does not know them. Do not invent values.
- Give `end` a `reason`, such as `"dropped_object"`, to group failures by what went wrong.
- A recording problem is logged and never stops your run. Use `strict=True` while setting up to turn
  it into an error.
- If your loop crashes, nothing is saved, because a crash is not a robot failure.
- Long episodes: `ring_chunks=20` keeps only the last 20 predictions in memory.

### Several environments at once

Open one episode per environment and end each one when it finishes.

<!-- example: parallel -->
```python
from faultline import Recorder
from faultline.schema import EnvIdentity, PolicyIdentity

recorder = Recorder(
    "faultline-store",
    policy=PolicyIdentity(name="my-policy", checkpoint="checkpoints/step-40000"),
    env=EnvIdentity(benchmark="my-benchmark", task="pick-cube"),
)

observations = [env.reset(seed=i)[0] for i, env in enumerate(envs)]
running = {
    i: recorder.episode(observation=obs, seed=i, max_steps=MAX_STEPS)
    for i, obs in enumerate(observations)
}
for step in range(MAX_STEPS):
    chunks = policy.infer_batch(observations)  # shape (envs, actions, action_dim)
    for i, episode in list(running.items()):
        episode.inference(observations[i], chunks[i])  # this environment's part only
        action = chunks[i][0]
        obs, reward, terminated, truncated, info = envs[i].step(action)
        episode.step(action, obs, reward=reward, done=terminated)
        observations[i] = obs
        if terminated or step == MAX_STEPS - 1:
            episode.end(success=info["is_success"])
            del running[i]
```

If you stop early, call `episode.discard()` for the episodes that are still open.

### The model is a server

Record on the simulator side, where the loop is. Record the request exactly as you sent it.

<!-- example: model-server -->
```python
request = {"observation/image": obs["image"], "observation/state": obs["state"], "prompt": "pick"}
reply = client.infer(request)
episode.inference(request, reply["actions"], noise=reply.get("noise"))
```

`noise` is the random input the model used. Most servers do not return it. That is fine for now;
[step 5](#my-model-hides-its-noise) explains what it changes.

### What recording alone cannot do

A capsule recorded this way can be inspected but not replayed, because FaultLine does not yet know
how to run your stack. Evidence that was not recorded cannot be added later, so the capsules you save
now stay inspect-only. Continue with step 2 to get replayable ones.

## 2. Write the two adapters

An adapter is a small class that tells FaultLine how to run your simulator or your model. Start from
a package that already works, and replace it piece by piece:

```bash
faultline adapter new my-robot
pip install -e ./faultline-my-robot
faultline adapter check --stack my-robot
```

As generated, it runs a tiny example robot and passes every check. Change one file, run the check,
then change the next. Every method has a comment saying what it must do.

The example policy only understands the example robot. While you work on `env.py`, replace it in
`stack.py` with a stand-in that returns random actions within your limits:

<!-- example: random-policy -->
```python
from faultline.placeholders import RandomPolicy

policy = RandomPolicy(low=[-1.0, -1.0], high=[1.0, 1.0])  # one value per action dimension
```

### The environment first: `env.py`

1. **`reset` and `step`**: call your simulator. Pass the seed to *every* random generator it uses.
   If your loop lets the scene settle before the first prediction, do that inside `reset`.
2. **`identity`**: the benchmark, task, and versions. No timestamps, random names, or temporary paths.
3. **`recipe` and `build`**: how to create the scene. Put every setting that changes the scene into
   `recipe(...).params`, and create the simulator from them in `build`. `build` runs before every
   episode, so keep the simulator and reuse it when the recipe has not changed.
4. **`channels`**: the values compared after each step. Include what decides success, such as object
   positions. Return them in `StepOutput.channels` under the same names.
5. **`snapshot` and `restore`**: the full simulator state. This is the hardest part and gives the most
   value. Start with `snapshot_restore=False`, get everything else passing, then add it.

There are two ways to save the state. Try them in this order if your simulator is deterministic and
episodes take seconds to simulate:

1. **Repeat the actions.** Save the seed and every action since the reset; `restore` resets and
   repeats them. This brings back hidden state too, so it is the easiest to get right.
2. **Save the state itself.** Faster for long or slow episodes, but easy to get subtly wrong. An
   engine's own save function may read back correctly and still continue differently. Believe the
   check, not the values you read back.

State that is easy to forget when you save it yourself:

- velocities, not only positions;
- contacts and solver caches, which physics engines often carry from one step to the next;
- step counters, timers, and random generators;
- controller, gripper, and previous-action state;
- anything a wrapper or your adapter remembers, such as earlier observations.

Snapshot values must be arrays of numbers or text. If your engine can only save its state as bytes,
store them with `np.frombuffer(data, dtype=np.uint8)`. Names of snapshot values and channels may use
letters, digits, `.`, `_`, and `-`.

### Then the model: `policy.py`

1. **`infer`**: take an `Observation`, return a chunk of actions with shape `(actions, action_dim)` in
   the units your environment expects. Include your pre- and post-processing.
2. **`identity`**: the checkpoint, its revision or hash, the device (`runtime`), how many actions
   `infer` returns (`chunk_size`), and how many of them are executed (`n_action_steps`).
3. **`sample_stochastic_input`**: the model's random input. Choose one:

   | Your model | Return | In `infer` |
   | --- | --- | --- |
   | Takes one noise tensor (most flow-matching models) | That tensor | Pass it in |
   | Draws noise several times (for example DDPM samplers) | A seed: `rng.integers(0, 2**31, size=1)` | Seed the generator the sampler uses, then run it |
   | Uses no randomness, or hides it | `None` | Nothing. If it hides it, see [step 5](#my-model-hides-its-noise) |

   In `infer`, use the value exactly as given and return the same value in
   `InferenceOutput.stochastic_input`. If your library does not let you pass a generator, call its
   sampler directly, or seed the library's global generator just before the call.
4. **`reset`**: clear everything the model remembers, such as action queues and caches.

FaultLine calls `infer` **once per chunk**, not once per step, and executes the first
`n_action_steps` actions itself. So:

- Return the whole chunk. Do not use a helper that returns one action at a time from a queue.
- If your model looks at several past observations, it would miss the ones between calls. Let the
  *environment* adapter keep the last few observations, return them in every `Observation`, and
  include them in `snapshot`.

### Last: `stack.py`

Set `max_steps`, and list `initial_state_ids` if your benchmark has fixed starting scenes. Keep heavy
imports and model loading out of the top of your files; load the model on the first `infer`.

## 3. Check what your stack supports

```bash
faultline adapter check --stack my-robot --store faultline-store
```

The check runs short episodes and measures every capability you declared. Save the result in the same
store you capture into, so capsules carry the measured capabilities.

Contact is where restoring usually goes wrong, and the default of 24 steps may end before the robot
touches anything. Snapshots are tested halfway through the test episode, so set `--steps` to at least
twice the number of steps your robot needs to reach an object. `probe_moves_scene` warns if an object
never moved.

| Failed check | Usual cause |
| --- | --- |
| `identity_stable` | `identity()` contains something that changes, such as a time or a temporary path |
| `recipe_deterministic` | `recipe()` contains a changing value, or a perturbation is missing from `params` |
| `reset_repeatable` | A random generator does not get the seed, or state is left over from the last episode |
| `reset_after_use` | `reset` keeps something from the last episode, such as velocities or gripper state. Restoring a snapshot hides this, so it is checked on its own. `build` must work after `close` |
| `physics_deterministic` | The simulator has randomness `reset` does not control, or leftover state |
| `snapshot_restore` | A restored run does not continue like the original; see step 2 |
| `probe_moves_scene` | Warning only: the test episode is too short to touch an object; use `--steps` |
| `step_draws_reported` | `step_perturbations` is declared, but `StepOutput.perturbation_draws` is empty |
| `inference_deterministic` | Leftover model state, or randomness the given noise does not control |
| `stochastic_input_control` | `infer` ignores the given noise, or does not return it |
| `channels_declared` | A declared channel is missing from the output, or a name is used twice |
| `model_input_exposed` | No policy channel has the layer `MODEL_INPUT` |
| `action_chunk_shape` | The chunk is not `(chunk_size, action_dim)`, or contains NaN |
| `lifecycle_and_resume` | `reset()` does not fully clean up after an interrupted episode |
| `records_valid` | An output cannot be stored, or a fresh capsule does not replay exactly |
| `capabilities_verified` | Summary: a capability is declared but failed above |

For every failure you have two honest choices: fix the cause, or declare that capability `False`.
Declaring it `False` is not a defect. It only limits what FaultLine will claim.

If a check fails by a tiny amount, such as `1e-7` from GPU rounding, measure the normal variation with
`faultline calibrate --stack my-robot`, then run the check with `--calibration latest`.

## 4. Replay and rerun

Let FaultLine run the episodes:

```bash
faultline capture --stack my-robot --store faultline-store --episodes 20
faultline replay <capsule> --store faultline-store      # same actions: does the simulator repeat?
faultline rerun <capsule> --store faultline-store       # same noise: does the policy repeat?
faultline rerun <capsule> --store faultline-store --fresh-noise -n 20 --reference-rate 0.35
faultline baseline --stack my-robot --store faultline-store   # how often do clean episodes fail?
faultline validate <capsule> --store faultline-store    # is this failure more than chance?
faultline minimize <capsule> --store faultline-store    # which perturbations does it need?
faultline promote <capsule> --name <name> --store faultline-store   # keep it as a regression case
faultline diff <capsule> --store faultline-store        # where did they start to differ? also checks your reset
```

A stack's `oracles` name its failures. The default calls each failure by how the episode ended, such
as `timeout`. Add `DroppedObjectOracle` from `faultline.oracles` to find dropped objects, or write your
own; the first oracle that flags a failure names it, and reruns are judged by the same one.

`--reference-rate` is your normal failure rate. A failure counts as reproduced with fresh noise only
if it happens clearly more often than that.

Or keep recording in your own loop, now with your adapters' identities and measured capabilities:

<!-- example: for-stack -->
```python
from faultline import Recorder

recorder = Recorder.for_stack(stack, "faultline-store")  # or the name, "my-robot"
adapter = stack.env

adapter.build(adapter.recipe(None))
observation = adapter.reset(seed=7)
with recorder.episode(
    observation=observation, seed=7, max_steps=stack.max_steps, snapshot=adapter.snapshot
) as episode:
    success = run_my_episode(adapter, stack.policy, observation, episode)
    episode.end(success=success, reason=None if success else "timeout")
```

To get replayable capsules, also pass:

- `snapshot`: the state right after the reset, in the format your adapter's `restore` accepts;
- `noise` to `inference`, if the model is stochastic;
- `channels` to `inference` and `step`, with the names your adapters declare;
- `reason` to `end`, with the same words your adapters use. FaultLine uses `"timeout"` when the step
  budget runs out.

### Prepare training data

A failed run shows what goes wrong, not what the robot should have done. The right actions come from your
**demonstrations**: recordings of the task done correctly, usually the ones you trained on. FaultLine
keeps them all and adds copies that look like the failure.

First, choose what to cover. The range must include the value that fails:

```bash
faultline repair plan <name> --train light=0.3:1.0 --out plan.json
```

Then tell FaultLine how to write your demonstrations. It decides which one to copy and with which
change; you apply the change and save the result in the format your trainer reads:

<!-- example: demonstrations -->
```python
class MyDemonstrations:
    source = "my-team/cup-demos"
    revision = "v1"  # or None

    def count(self):
        return len(my_recordings)

    def write(self, copies, out_dir):
        for i, copy in enumerate(copies):
            recording = my_recordings[copy.demo]
            # copy.changes is {} for the original, or for example {"light": 0.4}
            images = render_again(recording, copy.changes)
            save_recording(out_dir / f"{i:05d}", images, recording["actions"])
```

`render_again` stands for your own code. Edit the images if the change is a simple one, such as colour
([PushT](../packages/faultline-pusht/src/faultline_pusht/repair.py)), or repeat the actions in your
simulator with the change applied
([toy stack](../packages/faultline-mujoco/src/faultline_mujoco/demonstrations.py)).

Add `demonstrations=MyDemonstrations()` to the `Stack` in `stack.py`, and make the data:

```bash
faultline repair prepare plan.json --out training-data
```

By default half of the examples are unchanged originals; `repair plan --clean-fraction` sets another share.
`lineage.json` records the plan, the failure, and the source.

Two limits:

- The cause must be one of the settings in your `perturbation_space`. A failure in the unchanged scene
  needs new demonstrations of that scene.
- The recorded actions must stay correct. That holds for camera, colour, and light. If the change moves
  an object, record new demonstrations instead.

### Compare checkpoints

Train however you like, then compare:

```bash
faultline verify plan.json --checkpoint <new checkpoint>
```

To also test conditions that you keep out of training, add them to `repair plan`, for example
`--held-out dimmer:light=0.2`.

`verify` runs the old and the new checkpoint on the same episodes: the capsules, their region, the
held-out conditions, and clean scenes. It shows both side by side, with intervals and the episodes that were
fixed or newly broken, and gives no verdict: whether the new checkpoint is good enough is up to you. Your
policy adapter must load the checkpoint named in `FAULTLINE_POLICY_CHECKPOINT`.

If you are satisfied, record it. From then on the gate guards this fix:

```bash
faultline accept <name> --note "why it is good enough"
```

### Gate new checkpoints

Once you have accepted a fix, check every later checkpoint for the failure's return:

```bash
faultline gate --stack my-robot --checkpoint <candidate> --store faultline-store
```

The gate reruns each fixed case and compares clean episodes with your stack's own checkpoint, or with
the one given as `--reference`. Cases without an accepted fix are listed and do not
block. Clean episodes are only reported, unless you set the largest loss you accept, for example
`--clean-limit 0.1`. Raise `--clean-episodes` if the gate then cannot tell.

| Answer | Exit code | Meaning |
| --- | --- | --- |
| passed | 0 | Every fixed failure is still fixed, and any clean loss is within your limit, if you set one |
| blocked | 1 | A fixed failure is back, or clean episodes are worse than your limit |
| (error) | 2 | Wrong use, or the checkpoint did not load |
| cannot tell | 3 | A case could not run, the episodes did not decide, or no fix is accepted yet |

In GitHub Actions, install your stack as usual, then use the action. Policies that need a GPU need a
runner of your own that has one:

```yaml
jobs:
  gate:
    runs-on: [self-hosted, gpu]
    timeout-minutes: 720
    steps:
      - uses: actions/checkout@v4
      - uses: SabariIyyappan/FaultLine@main  # better: pin a commit
        with:
          stack: my-robot
          checkpoint: /models/candidate
          store: /data/faultline-store
```

It writes a table to the run's summary page and the JSON report to `faultline-gate.json`, and its
`verdict` output is `passed`, `blocked`, `cannot_tell`, or `error`. Only `passed` is green. Keep the store on
the runner's own disk: it holds your fixed cases and the reference's results, which later gates reuse.
Do not run two gates on one store at the same time, and do not run untrusted pull requests on your own
runner.

## 5. When your stack cannot do everything

| Your stack | Best result FaultLine will claim |
| --- | --- |
| Saves and restores state, repeats exactly, and accepts the noise | Exact replay |
| Saves and restores state, but hides the noise or does not repeat exactly | Same trajectory |
| Only resets to the same starting scene | Statistical: the failure happens clearly more often than normal |
| None of these | Not reproduced; the evidence is still saved |

### My simulator cannot restore state

Set `snapshot_restore=False`. If the same seed gives the same starting scene, keep
`restageable_initial_condition=True`. `replay` is then unavailable, but `rerun` starts from the seed
and measures how often the failure comes back.

Before you settle for this, try repeating the actions, as described in
[step 2](#the-environment-first-envpy). It needs only a deterministic simulator.

### My model hides its noise

Return `None` from `sample_stochastic_input` and set `stochastic_input_control=False` and
`deterministic_inference=False`. `replay` still works, because it does not call the model. `rerun`
measures how often the failure comes back.

If you can change the server, let it accept a seed with each request. This is usually a few lines and
makes exact reruns possible.
