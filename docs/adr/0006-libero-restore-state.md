# ADR 0006: State needed to restore a LIBERO scene exactly

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

A capsule must restore a scene so that the same actions produce the same states and the policy sees
the same observations. Restoring MuJoCo's state alone was not enough for LIBERO. `sim_qpos` matched
exactly, but the end-effector reading was off by about 0.7 mm and image pixels by up to 134 levels.

The cause is robosuite's sensors. Each one has its own sampling clock and holds its last reading,
which lags the physics. Forcing an update on restore read newer values and advanced every clock.

## Decision

A LIBERO snapshot stores:

| State | Why |
| --- | --- |
| MuJoCo `mjSTATE_INTEGRATION` | Physics, including warm-start values |
| robosuite step counter, clock, and done flag | Horizon and timing |
| Gripper `current_action` | The gripper integrates its command over steps |
| Each enabled sensor's last reading | What the policy actually saw |
| Each enabled sensor's elapsed time, delay, and sampled flag | When it samples next |

Restore writes these back and never forces a sensor update. Perturbations are applied by the
construction recipe at reset, so they are not part of the snapshot.

## Alternatives considered

- **Physics state only:** smaller, but the observations differ as described above.
- **Replay from reset instead of restoring:** avoids the problem, but cannot start mid-episode,
  which substitution and minimization need.
- **Pickle the environment:** rejected by ADR 0003, and it holds live render contexts.

## Consequences

- Snapshots include the last camera images, so they are larger than the physics state alone.
- The sensor fields are private robosuite attributes. A robosuite upgrade may break them;
  `snapshot_restore` in `faultline adapter check` is the guard.
- Only fields found to matter are stored. The check passed on `libero_spatial` task 0, on Apple MPS
  and a Colab T4. Run it again for other tasks before trusting them.
