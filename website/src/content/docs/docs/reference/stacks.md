---
title: Included stacks
description: The ready-made robot stacks, how to install them, and what can be changed in each.
---

A stack is a policy with its simulator. These come with FaultLine, each as its own package. To use your own, see
[Connect your stack](../../guides/connect-your-stack/).

| Stack | Policy and simulator | Needs |
| --- | --- | --- |
| [`mujoco-toy`](#mujoco-toy) | Small scripted vision policy in MuJoCo | Any computer |
| [`pusht`](#pusht) | Diffusion Policy on PushT | GPU or Apple silicon recommended, Python 3.12 |
| [`libero-smolvla`](#libero-smolvla) | SmolVLA on LIBERO | Linux with a GPU, Python 3.12 |
| [`maniskill-pushcube`](#maniskill-pushcube) | Small PPO policy on ManiSkill3 | Vulkan. GPU optional |

Install each one together with the core from the same version. The settings below can be changed with
`faultline capture -p NAME=VALUE`.

## `mujoco-toy`

Made for learning and testing. See [Install](../../install/).

| Setting | Meaning | Range | Normal |
| --- | --- | --- | --- |
| `camera_dx`, `camera_dy` | Camera moved, in metres | -0.05 to 0.05 | 0 |
| `camera_yaw` | Camera turned, in degrees | -15 to 15 | 0 |
| `light` | Brightness of the light | 0.08 to 1.0 | 0.8 |
| `obs_noise_std` | Noise in the camera image | 0 to 60 | 0 |

It can prepare training data, from its own successful runs.

## `pusht`

The public checkpoint [`lerobot/diffusion_pusht`](https://huggingface.co/lerobot/diffusion_pusht) pushes a T-shaped
block onto a target.

```bash
pip install \
  "faultline @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline" \
  "faultline-pusht[diffusion] @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline-pusht"
faultline capture --stack pusht -p red=0.5 --episodes 10
```

| Setting | Meaning | Range | Normal |
| --- | --- | --- | --- |
| `brightness`, `red`, `blue` | Strength of all colours, or of one | 0.3 to 1.5 | 1 |
| `shift_x`, `shift_y` | Image moved, in whole pixels | -16 to 16 | 0 |

It can prepare training data from the public human demonstrations, and train with LeRobot. Install
`faultline-pusht[repair]` for that. Check the stack with `--steps 64`, because the robot first touches the block after
about 20 steps.

## `libero-smolvla`

[SmolVLA](https://huggingface.co/lerobot/smolvla_libero) controls a robot arm in the LIBERO benchmark.

```bash
pip install \
  "faultline @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline" \
  "faultline-lerobot[smolvla] @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline-lerobot" \
  "faultline-libero[smolvla] @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline-libero"
MUJOCO_GL=egl faultline adapter check --stack libero-smolvla
```

| Setting | Meaning | Range | Normal |
| --- | --- | --- | --- |
| `camera_dx`, `camera_dy`, `camera_dz` | Camera moved, in metres | -0.10 to 0.10 | 0 |
| `light_scale` | Strength of the light | 0.2 to 1.6 | 1 |

| Variable | Meaning | Default |
| --- | --- | --- |
| `FAULTLINE_LIBERO_SUITE` | LIBERO suite | `libero_spatial` |
| `FAULTLINE_LIBERO_TASK` | Number of the task in the suite | `0` |
| `FAULTLINE_LIBERO_IMAGE_SIZE` | Camera image size in pixels | `360` |
| `FAULTLINE_DETERMINISTIC` | `1` makes the model repeat exactly, but slower | `0` |

It cannot prepare training data yet. There are ready-to-run [Colab notebooks](https://github.com/SabariIyyappan/FaultLine/blob/main/notebooks/README.md).

## `maniskill-pushcube`

A small policy that pushes a cube, with physics on the GPU or the CPU. It has no settings to change, so FaultLine can
replay and confirm its failures, but not look for their cause.

```bash
pip install \
  "faultline @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline" \
  "faultline-maniskill @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline-maniskill"
faultline adapter check --stack maniskill-pushcube
```

| Variable | Meaning | Default |
| --- | --- | --- |
| `FAULTLINE_MANISKILL_BACKEND` | `physx_cuda` or `physx_cpu` | CUDA if present |
| `FAULTLINE_MANISKILL_BATCH` | Scenes simulated together. Scene 0 is recorded | `1` |
| `FAULTLINE_MANISKILL_DETERMINISTIC` | `1` claims that GPU physics repeats. Only after the adapter check shows it | off |

Linux needs `libvulkan1`, and macOS needs `brew install molten-vk vulkan-loader`.
