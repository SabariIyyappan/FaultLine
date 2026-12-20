# ADR 0009: Shared engine layers under benchmark adapters

- **Status:** Proposed
- **Date:** 2026-12-20

## Context

An `EnvAdapter` today covers one whole stack: physics engine and benchmark together. Several benchmarks
share a physics engine, so the engine part gets written more than once. The toy MuJoCo adapter and the
LIBERO adapter each have their own code for saving and restoring MuJoCo's state.

Groups of benchmarks share an engine:

| Engine | Benchmarks built on it |
| --- | --- |
| MuJoCo | LIBERO, robosuite, MuJoCo Playground |
| SAPIEN | ManiSkill3, SimplerEnv, RoboTwin |

An engine's own save function is not the whole state, though. In LIBERO, restoring MuJoCo's
`mjSTATE_INTEGRATION` state left the arm reading about 0.7 mm off and images visibly different, because
robosuite's sensors and gripper keep state of their own (ADR 0006). In PushT, pymunk's pickle read back
correctly and then continued differently in every restore tested
([results](../results/pusht-diffusion.md)). So one engine adapter cannot cover a whole engine family by
itself.

## Decision

Split environment adapters into two layers:

- **Engine layer**, one per physics engine, in its own package: save and restore the engine's state,
  step it, render cameras, and report what it cannot save. For MuJoCo this is `mj_getState` and
  `mj_setState` with `mjSTATE_INTEGRATION`, plus rendering.
- **Benchmark layer**, one per benchmark, on top: tasks, initial conditions, success checks,
  perturbations, and the state the benchmark keeps outside the engine (for robosuite: sensor readings
  and clocks, gripper commands, step counters).

These are helper libraries, not a new contract. Every adapter still implements `EnvAdapter`, and
`faultline adapter check` still measures each one on its own; using an engine layer earns no capability
without the check. The core stays free of any engine.

Start with MuJoCo, taking the shared code out of the toy and LIBERO adapters, which must still pass the
check exactly as before. Add a second engine only when a stack that needs it is connected.

## Alternatives considered

- **One adapter per engine that covers every benchmark on it:** simple to describe, but wrong for
  LIBERO and PushT, where engine state alone did not restore the scene.
- **Keep one adapter per stack (today):** works, but repeats the engine code in every adapter and
  makes each new benchmark on a known engine cost almost as much as the first.
- **Put engine helpers in the core:** would make the core import simulators, which ADR 0001 forbids.

## Consequences

- A new benchmark on a supported engine needs only its benchmark layer.
- The guide must keep warning that an engine's save function may leave state out, and the check
  remains the judge.
- Engine layers are versioned with their engine. An engine upgrade can break every benchmark on it at
  once; the check in CI for each stack is the guard.
- The engine helpers must not grow into a second, engine-specific contract.
