---
title: Commands
description: Every FaultLine command, with all of its options.
---

<!-- Written by scripts/docs_reference.py. Change the code, then run it again. -->

Every command, with all of its options. `faultline <command> --help` shows the same in your terminal.

- **`<capsule>` or `<ref>`** is a capsule ID, the first characters of one (at least six), or the name you gave it with `promote`.
- **`--store`** is the folder that holds your capsules. Set `FAULTLINE_STORE` once instead of repeating it.
- **Exit codes** are explained in [Settings and exit codes](../settings/).

## Capture and look

Run your stack, save its failures, and see what was saved. Guide: [Quickstart](../../quickstart/).

### `faultline stacks`

List installed robot stacks.

```bash
faultline stacks
```

### `faultline capture`

Run episodes on a stack and capture flagged rollouts as capsules.

```bash
faultline capture --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--episodes` NUMBER | Number of episodes. | `10` |
| `--seed` NUMBER | Seed of the first episode. | `0` |
| `--perturb`, `-p` TEXT | Perturbation NAME=VALUE; repeatable. |  |
| `--init` TEXT | Initial state id; repeatable. Default: cycle all of the stack's. |  |
| `--max-steps` NUMBER | Override the step budget. |  |
| `--ring-chunks` NUMBER | Keep only the last N chunks. |  |
| `--all` | Also persist successes. | off |
| `--eval-id` TEXT | Evaluation id; default random. |  |

### `faultline list`

List capsules in the store.

```bash
faultline list [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--state` TEXT | Filter by lifecycle state. |  |
| `--limit` NUMBER | Most capsules to list. | `50` |

### `faultline show`

Show a capsule: identity, outcome, lifecycle, and reproduction attempts.

```bash
faultline show <ref> [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Capsule ID, unique prefix, or alias. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--json` | Print the full manifest. | off |

## Replay and diagnose

Bring a failure back, and find where it differs. Guide: [Replay a failure](../../guides/replay-and-diagnose/).

### `faultline replay`

Action replay: restore the scene and feed back the recorded actions.

```bash
faultline replay <ref> [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Capsule ID, unique prefix, or alias. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--stack` TEXT | Override the capsule's stack. |  |
| `--record`, `--no-record` | Record the attempt in the store. | `--record` |

### `faultline rerun`

Policy rerun: let the policy act again on the captured condition.

```bash
faultline rerun <ref> [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Capsule ID, unique prefix, or alias. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--stack` TEXT | Override the capsule's stack. |  |
| `-n` NUMBER | Number of reruns. | `1` |
| `--captured-noise`, `--fresh-noise` | Reuse the capsule's policy noise. | `--captured-noise` |
| `--seed-only` | Baseline: rebuild from seed only. | off |
| `--reference-rate` NUMBER | Clean failure rate of the task; needed to claim statistical reproduction. |  |
| `--record`, `--no-record` | Record the attempt in the store. | `--record` |

### `faultline calibrate`

Measure per-channel noise floors on this platform and store tolerances.

```bash
faultline calibrate --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--episodes` NUMBER | Known episodes to replay. | `5` |
| `--seed` NUMBER | Seed of the first episode. | `0` |
| `--margin` NUMBER | Tolerance = noise floor x margin. | `10.0` |
| `--min-tolerance` NUMBER | Smallest tolerance for any channel. | `0.0` |
| `--verification-mode` TEXT | default, deterministic, or cpu. | `default` |

### `faultline diff`

Replay a capsule and report where and why reproduction diverged.

```bash
faultline diff <ref> [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Capsule ID, unique prefix, or alias. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--stack` TEXT | Override the capsule's stack. |  |
| `--mode` TEXT | policy_rerun or action_replay. | `policy_rerun` |
| `--calibration` TEXT | Calibration ID, 'latest' for the stack, or 'none'. | `latest` |
| `--reset-check`, `--no-reset-check` | Also check the environment's own reset, which a replay does not use. | `--reset-check` |
| `--out` PATH | Write the JSON report here. |  |

## Confirm and find the cause

Decide whether a failure is more than chance, and what it needs. Guide: [Confirm a failure](../../guides/confirm-and-find-the-cause/).

### `faultline baseline`

Measure how often the policy fails clean episodes, for `faultline validate`.

```bash
faultline baseline --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--episodes` NUMBER | Number of clean episodes. | `50` |
| `--seed` NUMBER | Seed of the first episode; keep it apart from capture seeds. | `1000000` |
| `--max-steps` NUMBER | Override the step budget. |  |
| `--resume` | Continue an interrupted run. | off |

### `faultline validate`

Rerun failures with fresh noise and decide which ones are more than chance.

```bash
faultline validate <ref>... [options]
```

| Argument | Meaning |
| --- | --- |
| `refs` | Capsule IDs, unique prefixes, or aliases. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--stack` TEXT | Override the capsules' stack. |  |
| `--baseline` TEXT | Baseline ID, or 'latest' for the stack. | `latest` |
| `--alpha` NUMBER | Chance of a false verdict per capsule. | `0.05` |
| `--margin` NUMBER | How far above the clean rate it must be. | `0.1` |
| `--look` NUMBER | Attempts at which to decide; repeatable. Default 5, 10, 20, 40. |  |
| `--resume` | Continue an interrupted run. | off |
| `--out` PATH | Write the JSON reports here. |  |

### `faultline minimize`

Find the smallest perturbation that still causes a confirmed failure.

```bash
faultline minimize <ref> [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Confirmed capsule: ID, unique prefix, or alias. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--stack` TEXT | Override the capsule's stack. |  |
| `--baseline` TEXT | Baseline ID, or 'latest' for the stack. | `latest` |
| `--budget` NUMBER | Most reruns the search may use. | `200` |
| `--halvings` NUMBER | Halving steps per remaining axis. | `3` |
| `--resume` | Continue an interrupted run. | off |
| `--out` PATH | Write the JSON report here. |  |

### `faultline promote`

Turn a confirmed capsule into a named regression case.

```bash
faultline promote <ref> --name TEXT [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Confirmed capsule: ID, unique prefix, or alias. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--name` TEXT | Name of the regression case. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |

### `faultline retire`

Take a capsule out of use as a regression case, with a reason.

```bash
faultline retire <ref> --reason TEXT [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Capsule ID, unique prefix, or alias. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--reason` TEXT | Why it is no longer needed. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |

## Prepare training data

Turn a named failure into training data. Guide: [Prepare training data](../../guides/prepare-training-data/).

### `faultline repair plan`

Choose the failures to fix and the range of conditions the training data may cover.

```bash
faultline repair plan <ref>... --out PATH --train TEXT [options]
```

| Argument | Meaning |
| --- | --- |
| `refs` | Promoted capsules to fix. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--out` PATH | Write the plan here. | required |
| `--train` TEXT | Range repair data may use, AXIS=LOW:HIGH; repeatable. | required |
| `--held-out` TEXT | Condition kept out of training, NAME:AXIS=VALUE[,AXIS=VALUE]. |  |
| `--clean-fraction` NUMBER | Share of unchanged examples. | `0.5` |
| `--episodes` NUMBER | Paired episodes per group. | `40` |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--stack` TEXT | Override the capsules' stack. |  |

### `faultline repair prepare`

Make training data that stays within the plan.

```bash
faultline repair prepare <plan-file> --out PATH
```

| Argument | Meaning |
| --- | --- |
| `plan-file` | Plan from `faultline repair plan`. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--out` PATH | Directory for the training data. | required |

### `faultline repair train`

Hand the data to the stack's trainer. Any other trainer works too; see `faultline verify`.

```bash
faultline repair train <plan-file> --data PATH --out PATH
```

| Argument | Meaning |
| --- | --- |
| `plan-file` | Plan from `faultline repair plan`. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--data` PATH | Directory from `faultline repair prepare`. | required |
| `--out` PATH | Directory for the new checkpoint. | required |

## Compare and guard

See whether a new checkpoint is better, and keep old failures out. Guides: [Compare two policies](../../guides/compare-policies/) and [Block old failures in CI](../../guides/gate-in-ci/).

### `faultline verify`

Compare the old and the new checkpoint on the same episodes. What it means is up to you.

```bash
faultline verify <plan-file> --checkpoint TEXT [options]
```

| Argument | Meaning |
| --- | --- |
| `plan-file` | Plan from `faultline repair plan`. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--checkpoint` TEXT | The new checkpoint: a path or Hub ID. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--lineage` PATH | lineage.json of the training data, if any. |  |
| `--resume` | Continue an interrupted run. | off |
| `--out` PATH | Write the JSON report here. |  |

### `faultline accept`

Record that your team accepts the latest repair of a case. `gate` then guards it.

```bash
faultline accept <ref> [options]
```

| Argument | Meaning |
| --- | --- |
| `ref` | Regression case: name, ID, or unique prefix. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--note` TEXT | Why the team accepts it. |  |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |

### `faultline gate`

Check that a checkpoint brings back no fixed failure.

Exits with 0 if it passed, 1 if it is blocked, 2 on wrong use, and 3 if the gate cannot tell.

```bash
faultline gate --stack TEXT --checkpoint TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--checkpoint` TEXT | The checkpoint to judge: a path or Hub ID. | required |
| `--reference` TEXT | Checkpoint for the clean comparison. Default: the stack's own. |  |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--clean-episodes` NUMBER | Pairs of clean episodes. | `40` |
| `--clean-limit` NUMBER | Largest accepted loss on clean episodes, e.g. 0.1. Default: report it. |  |
| `--resume` | Continue an interrupted run. | off |
| `--out` PATH | Write the JSON report here. |  |
| `--markdown` PATH | Append a short Markdown summary to this file. |  |

## Connect a stack

Create and check the adapters for your own policy and simulator. Guide: [Connect your stack](../../guides/connect-your-stack/).

### `faultline adapter new`

Create a starter adapter package that already runs; replace it piece by piece.

```bash
faultline adapter new <name> [options]
```

| Argument | Meaning |
| --- | --- |
| `name` | Stack name, such as my-robot. |

| Option | Meaning | Default |
| --- | --- | --- |
| `--out` PATH | Folder to create the package in. | `.` |

### `faultline adapter check`

Measure what a stack's adapters actually do. Exits non-zero on any failed check.

```bash
faultline adapter check --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--seed` NUMBER | Seed of the probe rollouts. | `7` |
| `--init` TEXT | Initial state id; default the first. |  |
| `--steps` NUMBER | Steps per probe rollout. | `24` |
| `--calibration` TEXT | Calibration ID, 'latest' for the stack, or 'none'. | `none` |
| `--save`, `--no-save` | Store the report; capture then uses the measured set. | `--save` |
| `--out` PATH | Write the JSON report here. |  |

## For FaultLine's own development

You will rarely need these. They measure FaultLine itself and publish its file formats.

### `faultline version`

Print the FaultLine version.

```bash
faultline version
```

### `faultline schema export`

Generate JSON Schemas for the public contracts.

```bash
faultline schema export [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--out` PATH | Directory to write schemas to. | `schemas` |
| `--check` | Fail if checked-in schemas are stale. | off |

### `faultline bench capture`

Report capture overhead and bytes per capsule for a stack.

```bash
faultline bench capture --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--episodes` NUMBER | Number of episodes. | `20` |
| `--seed` NUMBER | Seed of the first episode. | `0` |
| `--recorder` | Measure the recorder in a plain test loop. | off |

### `faultline experiment reproduction`

Compare reproduction from capsules with reproduction from seeds.

```bash
faultline experiment reproduction --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--clean-episodes` NUMBER | Clean episodes for the reference failure rate. | `100` |
| `--discovery-episodes` NUMBER | Episodes with random perturbations. | `100` |
| `--attempts` NUMBER | Reruns per arm per capsule. | `10` |
| `--max-capsules` NUMBER | Capsules evaluated per pool. | `20` |
| `--seed` NUMBER | Seed of the first episode. | `0` |
| `--resume` | Continue an interrupted run with the same settings. | off |
| `--out` PATH | Write the JSON report here. |  |

### `faultline experiment drift-capture`

Capture the drift bench's failures on the reference setup, with native noise.

```bash
faultline experiment drift-capture --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--failures` NUMBER | Failures to capture. | `12` |
| `--max-episodes` NUMBER | Stop after this many episodes. | `200` |
| `--seed` NUMBER | Seed of the first episode. | `0` |
| `--async-delays` TEXT | Async inference with arrival delays LOW-HIGH, in steps. |  |
| `--resume` | Continue an interrupted capture. | off |

### `faultline experiment drift`

Rerun the captured failures on this setup, for every arm of the drift bench.

```bash
faultline experiment drift --stack TEXT --condition TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--condition` TEXT | Label of the setup this run is on. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--attempts` NUMBER | Fresh-noise reruns in arms A and B; 0 skips both arms. | `3` |
| `--async-delays` TEXT | Use the async capture with delays LOW-HIGH, in steps. |  |
| `--resume` | Continue an interrupted run. | off |
| `--out` PATH | Write the JSON report here. |  |

### `faultline experiment drift-bugs`

Plant each known bug and check who names its layer: FaultLine or a plain diff.

```bash
faultline experiment drift-bugs --stack TEXT [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--stack` TEXT | Installed stack name. | required |
| `--store` PATH | Capsule store directory (env: FAULTLINE_STORE). | `.faultline` |
| `--bug` TEXT | Only this bug; repeatable. |  |
| `--per-bug` NUMBER | Failures per bug. | `3` |
| `--resume` | Continue an interrupted run. | off |
| `--out` PATH | Write the JSON report here. |  |
