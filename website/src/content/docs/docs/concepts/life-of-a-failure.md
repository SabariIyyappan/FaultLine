---
title: The life of a failure
description: The states a failure passes through, from a first candidate to a guarded fix.
---

`faultline list` shows a state for each capsule. It tells you what has been done and what can come next.

| State | Meaning | Set by |
| --- | --- | --- |
| `candidate` | It failed once. Nothing is known yet | `capture`, recorder |
| `rejected` | It does not fail more often than normal | `validate` |
| `flaky` | Unclear, even after 40 reruns | `validate` |
| `confirmed` | It fails clearly more often than normal | `validate` |
| `minimized` | A simpler version was found and took its place | `minimize` |
| `promoted` | A named case, waiting for a fix | `promote` |
| `repaired` | A new checkpoint was compared with the old one | `verify` |
| `verified` | Your team accepted the fix. The gate guards it | `accept` |
| `retired` | No longer used, with a reason | `retire` |

The usual path is:

```text
candidate → confirmed → promoted → repaired → verified
```

`minimize` is optional. It leaves the original as `minimized` and adds a new `confirmed` capsule with the simpler
condition, and that one goes on.

Two more states are rare. `validated` is a short step on the way to `confirmed`. `regressed` comes from older versions of
FaultLine, where `verify` gave a verdict.

## Rules

- **Steps cannot be skipped.** For example, you cannot prepare data for a failure that was never confirmed. FaultLine
  tells you what is missing.
- **Nothing is overwritten.** `faultline show` lists every change with its time and evidence.
- **The gate does not change states.** Otherwise a bad checkpoint would be blocked once and pass the next time.

To list one state only, use `faultline list --state promoted`.
