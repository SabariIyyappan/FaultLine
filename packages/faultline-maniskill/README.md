# faultline-maniskill

ManiSkill3 for FaultLine, with physics on the GPU or the CPU: `PushCube-v1`, state observations,
and a small PPO policy trained for the [drift bench](../../docs/results/drift-bench-protocol.md).

```bash
pip install ./packages/faultline ./packages/faultline-maniskill
faultline adapter check --stack maniskill-pushcube
```

| Setting | Meaning |
| --- | --- |
| `FAULTLINE_MANISKILL_BACKEND` | `physx_cuda` (GPU physics) or `physx_cpu`; default: CUDA if present |
| `FAULTLINE_MANISKILL_BATCH` | Scenes simulated together; the recorded episode is scene 0 (default 1) |
| `FAULTLINE_MANISKILL_DETERMINISTIC` | `1` to claim that GPU physics repeats, after the adapter check shows it |
| `FAULTLINE_POLICY_DEVICE` | Device for the policy network (default: CUDA if present, else CPU) |

## How state is saved

Restoring ManiSkill's own state dictionary is not exact: on CPU physics the cube's spin differed by
about 0.2% on the next step, because PhysX keeps contact and solver state it does not expose. The
adapter saves the seed and every command since the reset, and restores by repeating them. It also
saves the state dictionary, checks the result against it, and falls back on it when the physics does
not repeat, as can happen on the GPU.

## Requirements

SAPIEN needs a Vulkan driver even without cameras. On Linux with an NVIDIA GPU, install `libvulkan1`
(the Colab notebook does this). On macOS, install MoltenVK (`brew install molten-vk vulkan-loader`);
CPU physics only.

## The policy

`python -m faultline_maniskill.train` trains it on CPU physics in about 20 minutes and keeps the
checkpoint whose success rate, with its sampling noise on, is closest to `--target` (0.6), so that
the policy still fails. The PPO follows CleanRL's design with the settings of ManiSkill's PPO baseline
for state-based PushCube.
