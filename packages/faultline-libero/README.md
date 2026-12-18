# faultline-libero

[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) environment adapter for FaultLine, and
the `libero-smolvla` stack that pairs it with SmolVLA through
[`faultline-lerobot`](../faultline-lerobot).

```bash
pip install "faultline-libero[smolvla] @ git+https://github.com/SabariIyyappan/FaultLine@<ref>#subdirectory=packages/faultline-libero"
MUJOCO_GL=egl faultline adapter check --stack libero-smolvla
```

Linux with EGL rendering and a GPU is expected; see the
[Colab notebooks](../../notebooks/README.md). This package lives outside the development
workspace lock ([ADR 0005](../../docs/adr/0005-heavy-adapters-outside-the-workspace-lock.md)).

## What it matches

The adapter reproduces LeRobot's LIBERO evaluation setup (`lerobot-eval --env.type=libero`):
360x360 agent-view and wrist cameras rotated by 180 degrees, an 8-D state (end-effector position,
axis-angle orientation, gripper), 20 Hz relative control, hard resets, the benchmark's fixed
initial states, 10 no-op settle steps, and LeRobot's per-suite step budgets.

## Capture and replay

- **Construction recipe:** suite, task, camera and control settings, perturbations, and SHA-256 of
  the task's BDDL file and initial-state file. A recipe built against different LIBERO assets is
  refused.
- **Snapshot:** MuJoCo's full integration state, robosuite's step counter and clock, the Panda
  gripper's integrated command, and each sensor's sampling clock and last reading. `faultline adapter check` verifies that restore is exact.
- **Perturbations:** agent-view camera shifts (`camera_dx`, `camera_dy`, `camera_dz`, metres) and
  `light_scale`, applied to the compiled model on every build.

## Configuration

The `libero-smolvla` stack reads `FAULTLINE_LIBERO_SUITE`, `FAULTLINE_LIBERO_TASK`,
`FAULTLINE_LIBERO_IMAGE_SIZE`, `FAULTLINE_POLICY_CHECKPOINT`, `FAULTLINE_POLICY_REVISION`,
`FAULTLINE_POLICY_DEVICE`, and `FAULTLINE_DETERMINISTIC`; see `faultline_libero/stack.py`.
The default policy is `lerobot/smolvla_libero` pinned to a fixed Hub commit.
