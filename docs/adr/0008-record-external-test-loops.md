# ADR 0008: Record external test loops

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

ADR 0007 decided that teams connect first through a recorder in their own test loop. Public stacks
show what such a loop looks like:

- The simulator side owns the loop and calls a model server. Only observations and action chunks
  cross the wire; noise and seeds usually do not.
- Chunks are partly executed and then replanned, so the number of steps per inference varies.
- Some loops let the scene settle for several steps before the first inference.
- Some loops keep no per-episode seed or initial-state ID at all.
- Many environments may run at once, so several episodes are open at the same time.

The v0.1 contracts assume FaultLine ran the episode: a seed and a step budget are required, every
step belongs to an inference, and `CaptureSession` needs both adapters.

## Decision

**One capture path.** `CaptureSession` takes a `StackDescription`: identities, capabilities,
channels, perturbation space, and an optional snapshot function. `describe_adapters` builds one from
Level 2 adapters. `faultline.Recorder` builds one from plain data. Joining, storage, and oracles are
shared. Each recorded episode owns its own session.

**Contract changes.**

- `EpisodeInfo.seed` and `EpisodeInfo.max_steps` may be `null`, meaning "not recorded". Existing
  capsules load unchanged and keep their IDs. Operations that need a missing value refuse and say so.
- Steps may come **before** the first inference. Any later step without an inference is still
  rejected. Action replay supports such capsules; policy reruns refuse them for now, because the
  rerun would have to repeat the team's own settling steps.
- `EpisodeContext` carries an `EpisodeInfo` instead of an `EpisodeSpec`. A spec describes an episode
  to run; the context describes one that is already running and may not know its seed.
- `RunnerAdapter` is removed. It was never used, and the recorder is the Level 1 contract.

**Rules for the recorder.**

- A recording error never breaks the team's run. It is logged and counted, and that episode's
  capsule is dropped. `strict=True` raises instead.
- A crash in the loop is not a robot failure. If the loop raises, or never calls `end`, no capsule is
  written and the exception passes through unchanged.
- Arrays are copied when they are recorded, because simulators reuse buffers.
- Capabilities describe the evidence in *this* capsule. From identities alone every capability is
  false. With an installed stack, a measured capability is kept only if the matching evidence (a
  snapshot, the policy noise, a seed) was recorded.

## Alternatives considered

- **A separate recorder format:** simpler to write, but it would create a second capture path that
  can drift, and capsules that Level 2 could never replay.
- **Placeholder values for a missing seed or budget:** no schema change, but a reader could not tell
  a real seed 0 from an unknown one.
- **Upgrading old evidence-only capsules once adapters exist:** impossible. A snapshot that was never
  recorded cannot be recovered.

## Consequences

- JSON Schemas are regenerated. Readers written for v0.1 may reject a `null` seed or step budget.
- `CaptureSession` and `EpisodeContext` change incompatibly, which ADR 0004 allows before 1.0.
- Capsules recorded with identities alone stay evidence-only, even after the team adds adapters.
