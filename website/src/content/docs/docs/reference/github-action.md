---
title: GitHub Action
description: Inputs, outputs and exit codes of the FaultLine gate action.
---

The action runs [`faultline gate`](../commands/#faultline-gate) and writes the result to the run's summary page. For
advice on setting it up, see [Block old failures in CI](../../guides/gate-in-ci/).

```yaml
- uses: SabariIyyappan/FaultLine@v0.3.0
  with:
    stack: my-robot
    checkpoint: /models/candidate
    store: /data/faultline-store
```

It does not install FaultLine or your stack. Do that in an earlier step.

## Inputs

| Input | Meaning | Default |
| --- | --- | --- |
| `stack` | Name of an installed FaultLine stack | required |
| `checkpoint` | The checkpoint to judge, a path or Hub ID | required |
| `reference` | Checkpoint for the clean comparison | the stack's own |
| `store` | Capsule store that holds the fixed cases | `.faultline` |
| `clean-episodes` | Pairs of clean episodes | `40` |
| `clean-limit` | Largest accepted loss on clean episodes, for example `0.1` | only report it |
| `command` | How to start FaultLine, for example `uv run faultline` | `faultline` |
| `report` | Where to write the JSON report | `faultline-gate.json` |

## Outputs

| Output | Meaning |
| --- | --- |
| `verdict` | `passed`, `blocked`, `cannot_tell`, or `error` |
| `report` | Path of the JSON report. The file is missing after an error |

The step succeeds only if the verdict is `passed`.
