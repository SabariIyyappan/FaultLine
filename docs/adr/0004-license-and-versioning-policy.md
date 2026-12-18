# ADR 0004: License and versioning policy

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Companies must be able to adopt and contribute to FaultLine without legal friction, and depend on
it without surprise breakage (plan sections 19 and 20).

## Decision

- License: **Apache-2.0**, for its permissive terms and explicit patent grant. This matches the
  LeRobot ecosystem.
- Four things are versioned independently with semantic versioning: the **capsule schema**, the
  **adapter API**, the **CLI**, and the **Python API**.
- Before `1.0`, minor versions may break compatibility; every break is called out in the changelog.
- From `1.0`: breaking changes only in major versions, with at least one minor release of
  deprecation warnings first.
- Readers stay able to load older capsule schema versions whenever practical, through explicit
  migrations.

## Consequences

- Each package publishes its own version; the capsule `schema_version` is independent of package
  versions.
