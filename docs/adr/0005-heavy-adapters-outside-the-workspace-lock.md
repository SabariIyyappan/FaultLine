# ADR 0005: Heavy stack adapters live outside the workspace lock

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

ADR 0001 puts every stack integration in its own package under `packages/`, in one uv workspace
with one lockfile. The first real stacks break that assumption:

- `lerobot` 0.7 requires Python 3.12 or newer; the core supports 3.10 and newer.
- `hf-libero` pins `mujoco<3.4` and `robosuite==1.4.0`; the toy stack is developed against
  MuJoCo 4.
- Both pull in PyTorch, CUDA wheels, and Linux-only rendering. A single lock would force every
  core contributor to resolve and download them, or would make the lock unsatisfiable.

Companies integrating their own stacks face the same thing: their adapter's dependencies are not
ours to lock.

## Decision

- `faultline-lerobot` and `faultline-libero` live in `packages/` but are **excluded from the uv
  workspace**. Each has its own `pyproject.toml` with its own dependency ranges and is installed
  from a git subdirectory or, later, from PyPI:

  ```bash
  pip install "faultline-libero[smolvla] @ git+https://github.com/SabariIyyappan/FaultLine@<ref>#subdirectory=packages/faultline-libero"
  ```

- Heavy imports (`torch`, `lerobot`, `libero`, `robosuite`, `mujoco`) happen lazily, inside the
  adapters, never at module import. Pure logic (observation formatting, recipes, perturbation
  handling) stays importable without them and is unit-tested in the normal CI run.
- End-to-end validation of these adapters runs where the hardware is: the Colab notebooks, gated by
  `faultline adapter check`. Results are committed to `docs/results`.
- The rule for future adapters: inside the workspace if its dependencies resolve with the core on
  every supported Python; outside otherwise.

## Alternatives considered

- **Workspace members with uv conflict declarations:** keeps one lock, but encodes incompatible
  MuJoCo and Python ranges in it and still makes `uv lock` resolve PyTorch for core work.
- **Separate repositories:** clean isolation, but splits issues and slows contract changes before
  1.0. Moving an adapter out later stays easy because it already has its own `pyproject.toml`.

## Consequences

- Core CI cannot run these adapters end to end; the conformance kit run on Colab is the gate.
- Adapter packages declare `faultline` as a normal dependency and must keep working against the
  released core, which keeps the public API honest.
