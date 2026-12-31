---
title: Block old failures in CI
description: Check every new checkpoint for failures you already fixed, on your machine or in GitHub Actions.
---

Once you have [accepted a fix](../compare-policies/#decide), check every later checkpoint for the failure's return:

```bash
faultline gate --stack my-robot --checkpoint checkpoints/candidate
```

| Answer | Exit code | Meaning |
| --- | --- | --- |
| passed | 0 | Every fixed failure is still fixed, and any clean loss is within your limit, if you set one |
| blocked | 1 | A fixed failure is back, or clean episodes are worse than your limit |
| (error) | 2 | Wrong use, or the checkpoint did not load |
| cannot tell | 3 | A case could not run, the episodes did not decide, or no fix is accepted yet |

Only *passed* is success, so an untested case never looks fine.

## What it checks

- **Your fixed failures.** Each one is rerun until the answer is clear, at most 40 times. Named cases without an
  accepted fix are listed and do not block.
- **Clean episodes.** 40 normal scenes, compared with your stack's own checkpoint, or with the one you give as
  `--reference`. They are only reported.

To let clean episodes block too, set the largest loss you accept:

```bash
faultline gate --stack my-robot --checkpoint checkpoints/candidate --clean-limit 0.1
```

The gate then passes only if the loss is shown to be within 10 points. If it often cannot tell, raise
`--clean-episodes`.

## In GitHub Actions

Install your stack as usual, then use the action:

```yaml
jobs:
  gate:
    runs-on: [self-hosted, gpu]
    timeout-minutes: 720
    steps:
      - uses: actions/checkout@v4
      - uses: SabariIyyappan/FaultLine@v0.3.0
        with:
          stack: my-robot
          checkpoint: /models/candidate
          store: /data/faultline-store
```

The result appears as a table on the run's summary page. All inputs and outputs are in the
[GitHub Action reference](../../reference/github-action/).

- **Keep the store on the runner's disk.** It holds your fixed cases, and the reference's results, which later gates
  reuse.
- **A policy that needs a GPU needs a runner with one.** GitHub's standard runners have none.
- **Run one gate at a time** on one store.
- **Do not run pull requests from strangers** on your own runner.

## In another CI system

Run the command and use its exit code. `--markdown summary.md` writes the table, and `--out report.json` the full report.
