# ADR 0002: Contracts as pydantic models and JSON Schema

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

The capsule manifest, step and inference records, reproduction results, divergence reports, and
lifecycle states are shared contracts (plan section 25). They are read by other workstreams, other
languages, CI systems, and future versions of FaultLine.

## Decision

- Contracts are defined once as **pydantic v2 models** in `faultline.schema`, frozen and with
  unknown fields forbidden.
- Every top-level contract carries a `schema_version`.
- **JSON Schemas** are generated from the models into `schemas/` and checked in. CI fails when they
  are stale, so contract changes are always visible in review.
- Non-Python consumers (out-of-process adapters, CI tools, the viewer) rely on the JSON Schemas,
  not on Python.

## Alternatives considered

- **Hand-written JSON Schema:** language-neutral but drifts from the code.
- **Protobuf for everything:** strong for RPC (and still a candidate for the out-of-process adapter
  protocol), but awkward for human-readable manifests.

## Consequences

- Validation is automatic at every load and write.
- Schema evolution is explicit and reviewable; readers can dispatch on `schema_version`.
