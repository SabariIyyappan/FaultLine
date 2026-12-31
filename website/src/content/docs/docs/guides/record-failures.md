---
title: Record failures from your test loop
description: Add four calls to the test loop you already have, and every failed episode is saved.
---

You do not have to change how you test. Keep your loop, and tell FaultLine what happens in it. This takes a few lines
and works with any policy and simulator.

First [install the core](../../install/#into-your-own-project) in the environment where your tests run.

## Add the recorder

The recorder needs four calls: when an episode starts, when the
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

Each failed episode is now a [capsule](../../concepts/capsules/): a folder with the observations, actions,
outcome, and versions. Look at them:

```bash
faultline list --store faultline-store
faultline show <capsule> --store faultline-store
```

## Good to know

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

## Several environments at once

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

## The model is a server

Record on the simulator side, where the loop is. Record the request exactly as you sent it.

<!-- example: model-server -->
```python
request = {"observation/image": obs["image"], "observation/state": obs["state"], "prompt": "pick"}
reply = client.infer(request)
episode.inference(request, reply["actions"], noise=reply.get("noise"))
```

`noise` is the random input the model used. Most servers do not return it. That is fine for now;
[My model hides its noise](../connect-your-stack/#my-model-hides-its-noise) explains what it changes.

## What recording alone cannot do

You can inspect these capsules, but not replay them, because FaultLine does not yet know how to run your stack.
Evidence that was not recorded cannot be added later, so the capsules you save now stay inspect-only.
[Connect your stack](../connect-your-stack/) to get capsules you can replay.

## Record with a connected stack

Once your stack is connected, you can still use your own loop. Create the recorder from the stack, and it takes the
identities and measured capabilities from your adapters:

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
