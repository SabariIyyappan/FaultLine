# ADR 0019: Keep only what teams use in the core

- **Status:** Accepted
- **Date:** 2026-12-31
- **Changes:** the protocols and hooks that no command used

## Context

The core carried code that only produced FaultLine's own evidence: the reproduction experiment, the drift
bench, and the capture benchmark. Those runs are finished and published. Users saw their commands, and
adapters carried hooks for them. The core also declared protocols for features that were never built.

## Decision

**Removed:**

- the `experiment` and `bench` commands, and the modules behind them
- `NativeRandomness` (`seed_native`) and `plant_bug`, two optional adapter hooks for those experiments
- `FailureSource`, `Tracker`, and `ArtifactStore`, with `LocalArtifactStore` and the store's links. Nothing
  in FaultLine used them

**Kept:**

- the progress journal, now `faultline.journal`, because long commands resume from it
- async chunk arrival in the rollout, because replaying an async capsule needs it
- replay of capsules that hold every noise draw, which the drift bench captured

File formats and the store's layout do not change. Existing capsules and interrupted runs still work.

## Consequences

- An adapter that defines `seed_native` or `plant_bug` keeps working. The methods are not called any more.
- To repeat a published experiment, install [v0.3.0](https://github.com/SabariIyyappan/FaultLine/tree/v0.3.0),
  the last version that includes it.
- A protocol for finding failures or for storing artifacts elsewhere can come back with the feature that
  needs it.
