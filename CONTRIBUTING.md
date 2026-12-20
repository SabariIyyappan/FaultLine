# Contributing to FaultLine

Thanks for helping make robot-policy failures reproducible.

## Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. `uv sync` to create the development environment.
3. `uv run pre-commit install` to enable local hooks.

## Before opening a pull request

All of these must pass; CI runs the same commands:

```bash
uv run ruff check
uv run ruff format --check
uv run pyright
uv run lint-imports
uv run pytest
```

## Engineering rules

- **Core stays stack-agnostic.** `packages/faultline` must not import simulators, policy frameworks,
  runners, or trackers. Integrations live in adapter packages. `lint-imports` enforces this.
- **Contracts are reviewed changes.** Changes to the capsule schema, adapter protocols, reproduction
  levels, divergence reports, or lifecycle states need an ADR or RFC and regenerated JSON Schemas.
- **Capsules are untrusted input.** Never add a format that can execute code when loaded.
- **Evidence with every feature.** Each change ships with tests or a reproducible fixture.
- **Upstream first.** If a hook belongs in an open-source dependency such as LeRobot or LIBERO,
  propose it there and keep only a thin shim here.

## Commits

Small, focused commits with [Conventional Commit](https://www.conventionalcommits.org/) messages
(`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:`, `build:`, `chore:`), imperative mood,
subject line of 72 characters or fewer, and a body explaining *why* when it is not obvious.

## Architecture decisions

Significant decisions are recorded in [`docs/adr`](docs/adr). Copy the format of an existing ADR
and use the next free number.

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
