---
title: Install
description: Install FaultLine from GitHub, on its own or with a ready-made robot stack.
---

You need **Python 3.10 or newer** and **git**. macOS and Linux are tested.

## With the toy robot

This is what the [quickstart](../quickstart/) and the [tutorial](../tutorial/) use. The toy robot is a small MuJoCo
scene that needs no GPU and downloads no model.

```bash
python -m venv .venv
source .venv/bin/activate
pip install \
  "faultline @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline" \
  "faultline-mujoco @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline-mujoco"
```

Check that it works:

```bash
faultline version
faultline stacks
```

```text
0.3.0
mujoco-toy
```

:::caution[Not on PyPI]
`pip install faultline` installs a different project that owns that name. Always install from GitHub, as above.
:::

## Into your own project

To connect your own policy and simulator, install only the core, in the environment where your tests run:

```bash
pip install "faultline @ git+https://github.com/SabariIyyappan/FaultLine@v0.3.0#subdirectory=packages/faultline"
```

The core does not bring a simulator or a model library with it. Next:
[record failures from your test loop](../guides/record-failures/).

## With another included stack

SmolVLA with LIBERO, Diffusion Policy with PushT, and ManiSkill3 each have their own package. Most need a GPU. See
[Included stacks](../reference/stacks/).

## On Linux without a display

MuJoCo needs a way to draw images. Install the system libraries and choose EGL:

```bash
sudo apt-get install -y libegl1 libgl1 libosmesa6
export MUJOCO_GL=egl
```

## Update

Install all FaultLine packages again with the new version in place of `v0.3.0`. Update them together, because they
rely on each other. The [changelog](https://github.com/SabariIyyappan/FaultLine/blob/main/CHANGELOG.md) lists what changed.
