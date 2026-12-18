# ADR 0001: Workspace layout and core/adapter boundary

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

FaultLine must work with proprietary policies, simulators, robots, runners, and trainers (plan
section 12). If the core imports SmolVLA, LIBERO, MuJoCo, or vla-eval directly, it becomes a wrapper
around one stack, and installing it drags in heavy, GPU-oriented dependencies.

## Decision

- One repository, organised as a **uv workspace** with independently versioned packages under
  `packages/`.
- `packages/faultline` is the **core**: schema, IDs, adapter protocols, store, capture, replay,
  divergence, conformance kit, and CLI. Its runtime dependencies are limited to pydantic, numpy,
  pyarrow, and typer.
- Each stack integration is its own package (`faultline-mujoco`, later `faultline-lerobot`,
  `faultline-libero`, `faultline-vlaeval`). First-party adapters use only public core APIs.
- An **import-linter** contract forbids the core from importing third-party robotics stacks and
  trackers. CI fails if the boundary is crossed.

## Alternatives considered

- **Single package with optional extras:** simpler, but makes it easy to leak stack-specific code
  into the core and couples release cadences.
- **Separate repositories per adapter:** strongest isolation, but slows cross-cutting contract
  changes during the pre-1.0 period.

## Consequences

- Companies can depend on `faultline` alone and write their own adapters.
- Contract changes touch several packages in one pull request while still being versioned
  separately.
