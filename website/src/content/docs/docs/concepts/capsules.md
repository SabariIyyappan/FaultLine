---
title: Capsules
description: What FaultLine saves for each failure, where it is stored, and why it is safe to share.
---

A **capsule** is one episode with everything needed to work on it later. It is a folder of plain files:

| File | Contents |
| --- | --- |
| `manifest.json` | Which policy, environment, and versions, how the scene was built, and the outcome |
| `steps.parquet` | What happened at each simulator step |
| `inference.parquet` | What the policy predicted, and when |
| `arrays/` | Images, simulator state, and the policy's noise |

`faultline show <capsule>` prints a summary, and `--json` the whole manifest.

## Why the seed is not enough

A seed repeats the scene only if everything else is the same. It does not cover:

- the noise that the model draws, which often depends on the hardware;
- the simulator's hidden state, such as contacts;
- changed library versions, checkpoints, or preprocessing.

A capsule records these, so FaultLine can restore them. If the result still differs, it can show
[what changed](../../guides/replay-and-diagnose/).

## IDs

A capsule's ID is a fingerprint of its contents. If a file changes, the ID no longer fits, and FaultLine refuses to
load it. You can shorten an ID to its first characters, at least six, or [give the capsule a
name](../../guides/confirm-and-find-the-cause/#give-it-a-name).

## The store

Capsules live in a **store**, a folder called `.faultline` unless you choose another one with `--store` or the variable
`FAULTLINE_STORE`. It also keeps the state of each failure, calibrations, and test results. Add it to `.gitignore`: it
can grow large.

By default only failures are saved. `faultline capture --all` also saves successful episodes.

## Safe to share

Capsules never contain formats that can run code when they are opened, such as pickle. FaultLine checks every file's
fingerprint before using it. A capsule does contain your camera images and robot states, so look at what is in it before
you send it to someone.

Why it is built this way: [ADR 0003](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/adr/0003-capsule-file-formats-and-safe-loading.md).
