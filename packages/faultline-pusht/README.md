# faultline-pusht

[PushT](https://github.com/huggingface/gym-pusht) environment adapter for FaultLine, and the `pusht`
stack that pairs it with the public Diffusion Policy checkpoint
[`lerobot/diffusion_pusht`](https://huggingface.co/lerobot/diffusion_pusht).

```bash
pip install "faultline-pusht[diffusion] @ git+https://github.com/SabariIyyappan/FaultLine@<ref>#subdirectory=packages/faultline-pusht"
faultline adapter check --stack pusht --steps 64
faultline capture --stack pusht --episodes 10
```

Use at least 64 steps for the check: the robot first touches the block after about 20. The model runs
on a GPU if there is one; set `FAULTLINE_POLICY_DEVICE` to choose. It also runs on a Mac.

This adapter was first written by an AI agent that had only the
[guide](https://sabariiyyappan.github.io/FaultLine/docs/guides/connect-your-stack/), the starter template, and public documentation, as a test
of the guide. See the [results](../../docs/results/pusht-diffusion.md).

- **Snapshot:** the seed and every action since the reset. Restoring repeats them and raises an error
  if the state does not match. pymunk's own pickle moves the block on the next step, and saving only
  positions and velocities loses contact state.
- **Policy noise:** a seed. The checkpoint uses a DDPM sampler, which draws noise at each of its 100
  steps, so LeRobot's `noise` argument alone does not control it. The adapter calls the sampler with
  its own generator, through one private LeRobot method.
- **Perturbations:** brightness, red, blue, and whole-pixel camera shifts, applied to the rendered image.
  They change what the policy sees, never the physics.
- **Training data:** `faultline repair prepare` edits the images of the human demonstrations within the plan's
  ranges and `faultline repair train` fine-tunes the policy with LeRobot. Install the `repair` extra.
  Training logs stay local.
- **Observation history:** the model looks at the last two observations, so the environment adapter
  returns both.

This package lives outside the development workspace lock
([ADR 0005](../../docs/adr/0005-heavy-adapters-outside-the-workspace-lock.md)).
