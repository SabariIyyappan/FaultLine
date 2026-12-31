---
title: Connect your stack
description: Write two small adapters, one for your simulator and one for your model, so that FaultLine can run them.
---

A **stack** is your policy together with your simulator. Connect it once, and every FaultLine command works on it. You
write two adapters, and FaultLine tells you whether they are right.

If you only want to save and inspect failures, [recording them](../record-failures/) is enough.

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

## The environment first: `env.py`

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

### Saving the state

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

## Then the model: `policy.py`

1. **`infer`**: take an `Observation`, return a chunk of actions with shape `(actions, action_dim)` in
   the units your environment expects. Include your pre- and post-processing.
2. **`identity`**: the checkpoint, its revision or hash, the device (`runtime`), how many actions
   `infer` returns (`chunk_size`), and how many of them are executed (`n_action_steps`).
3. **`sample_stochastic_input`**: the model's random input. Choose one:

   | Your model | Return | In `infer` |
   | --- | --- | --- |
   | Takes one noise tensor (most flow-matching models) | That tensor | Pass it in |
   | Draws noise several times (for example DDPM samplers) | A seed: `rng.integers(0, 2**31, size=1)` | Seed the generator the sampler uses, then run it |
   | Uses no randomness, or hides it | `None` | Nothing. If it hides it, see [below](#my-model-hides-its-noise) |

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

## Last: `stack.py`

Set `max_steps`, and list `initial_state_ids` if your benchmark has fixed starting scenes. Keep heavy
imports and model loading out of the top of your files; load the model on the first `infer`.

## Check what your stack supports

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
| `snapshot_restore` | A restored run does not continue like the original; see [Saving the state](#saving-the-state) |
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

## Let FaultLine change the scene

FaultLine finds the cause of a failure among the settings you list, such as light or camera position. Without this
list it can still replay and confirm failures, but not [find their cause](../confirm-and-find-the-cause/) or
[prepare training data](../prepare-training-data/).

Return them from `perturbation_space` in `env.py`, each with its limits and its normal value:

<!-- example: perturbation-space -->
```python
from faultline.schema import AxisKind, PerturbationAxis, PerturbationSpace

SPACE = PerturbationSpace(
    name="cup-robot",
    version="1",
    axes=(
        PerturbationAxis(name="light", kind=AxisKind.CONTINUOUS, low=0.2, high=1.5, nominal=1.0),
        PerturbationAxis(
            name="camera_dx", kind=AxisKind.CONTINUOUS, units="m", low=-0.1, high=0.1, nominal=0.0
        ),
    ),
)
```

Then apply the values: `recipe(point)` puts them into `params`, `build` creates the scene from them, and
`capabilities` declares `build_time_perturbations=True`. The
[toy stack](https://github.com/SabariIyyappan/FaultLine/blob/main/packages/faultline-mujoco/src/faultline_mujoco/env.py) is a complete example. Try it with
`faultline capture --stack my-robot -p light=0.4`.

## Name your failures

A stack's `oracles` decide what counts as a failure and what to call it. The default calls each failure by how the
episode ended, such as `timeout`. Add `DroppedObjectOracle` from `faultline.oracles` to find dropped objects, or write
your own ([`FailureOracle`](../../reference/python-api/#failureoracle)). The first one that flags a failure names it,
and reruns are judged by the same one.

## Load another checkpoint

`verify` and `gate` run your stack with different checkpoints. They pass the name in the environment variable
`FAULTLINE_POLICY_CHECKPOINT`, so your policy adapter must load the checkpoint named there, if it is set.

## Try it

```bash
faultline capture --stack my-robot --store faultline-store --episodes 20
faultline list --store faultline-store
faultline replay <capsule> --store faultline-store
```

Next: [replay a failure and find what changed](../replay-and-diagnose/).

## When your stack cannot do everything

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
[Saving the state](#saving-the-state). It needs only a deterministic simulator.

### My model hides its noise

Return `None` from `sample_stochastic_input` and set `stochastic_input_control=False` and
`deterministic_inference=False`. `replay` still works, because it does not call the model. `rerun`
measures how often the failure comes back.

If you can change the server, let it accept a seed with each request. This is usually a few lines and
makes exact reruns possible.
