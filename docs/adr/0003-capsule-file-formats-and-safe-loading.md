# ADR 0003: Capsule file formats and safe loading

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Capsules will be shared between teams and published publicly (plan sections 13 and 21). A capsule
downloaded from the internet is untrusted input. Common ML formats such as pickle and unrestricted
`torch.load` can execute arbitrary code when loaded.

## Decision

A capsule is a directory:

| File | Format | Contents |
| --- | --- | --- |
| `manifest.json` | JSON, validated by schema | identity, provenance, recipe, capabilities, artifact references with SHA-256 |
| `steps.parquet` | Parquet | per-step environment-side records |
| `inference.parquet` | Parquet | per-inference policy-side records |
| `state/*.npz` | NumPy `.npz`, loaded with `allow_pickle=False` | simulator snapshots and arrays |
| `media/*` | MP4 / PNG | selected video and frames |

Rules:

- The capsule ID is the SHA-256 of the canonical manifest; the manifest references every artifact by
  SHA-256.
- Loading verifies every checksum before use and refuses artifacts whose resolved path escapes the
  capsule directory.
- Formats that can execute code on load are forbidden.
- Writes are atomic: build in a temporary directory, then rename into place.

## Alternatives considered

- **safetensors for arrays:** also safe; `.npz` is chosen for zero extra dependencies and support
  for non-tensor arrays. safetensors may be accepted as an additional format later.
- **Single archive file:** convenient for transfer; a `.tar` export of the same directory can be
  added without changing the layout.

## Consequences

- Shared capsules can be inspected safely.
- Tampering or corruption is detected at load time.
