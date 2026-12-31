---
title: Settings and exit codes
description: Environment variables that FaultLine reads, what its exit codes mean, and the files it writes.
---

FaultLine has no configuration file. Options come from the command line, and a few settings from environment variables.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `FAULTLINE_STORE` | Folder of the capsule store, instead of `.faultline` |
| `FAULTLINE_POLICY_CHECKPOINT` | Checkpoint a stack should load. `verify` and `gate` set it for you |
| `FAULTLINE_POLICY_REVISION` | Revision of that checkpoint, for stacks that load it from the Hugging Face Hub |
| `FAULTLINE_POLICY_DEVICE` | Device for the model, such as `cuda` or `cpu`, in the included stacks |
| `MUJOCO_GL` | How MuJoCo draws images. Use `egl` on Linux without a display |

Some included stacks have [settings of their own](../stacks/).

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | It worked. For `gate`: passed |
| 1 | A check failed. For `gate`: blocked. For `adapter check`: a capability is not what the stack declares |
| 2 | Wrong use, or something is missing. The message says what |
| 3 | Only `gate`: cannot tell |

An unexpected error also ends with 1, except in `gate`, where it ends with 2 so that it cannot be confused with a
blocked checkpoint.

`validate`, `minimize`, `verify`, and `diff` end with 0 whenever they finished, whatever they found. Use `gate` to stop
a CI job.

## Output

Results go to standard output and progress messages to standard error, so `faultline list > capsules.txt` saves only the
result. For use in scripts, most commands can write JSON with `--out`.

The formats of all JSON files are published as [JSON Schemas](https://github.com/SabariIyyappan/FaultLine/blob/main/schemas).
