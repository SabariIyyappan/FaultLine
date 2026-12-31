---
title: Confirm a failure and find its cause
description: Check that a failure is more than chance, find which changed condition it needs, and keep it as a named case.
---

One failed episode proves little, because most policies also fail now and then in normal scenes. Before you spend time
on a failure, check that its condition really makes things worse.

## Measure the normal failure rate

```bash
faultline baseline --stack my-robot
```

This runs 50 clean episodes, which means episodes without any change to the scene. You need it once per checkpoint. On
a slow stack, `--episodes` sets another number, and `--resume` continues an interrupted run.

## Confirm the failure

```bash
faultline validate <capsule>
```

FaultLine reruns the failure with fresh noise and counts how often the same failure happens. It stops as soon as the
answer is clear, after 5, 10, 20, or 40 reruns.

| Answer | Meaning | What to do |
| --- | --- | --- |
| `validated` | It fails clearly more often than normal | Go on to the cause |
| `rejected` | It does not fail more often than normal | Leave it. Fix something else |
| `flaky` | Still unclear after 40 reruns | Leave it, or look for a stronger condition |

An answer is final. The same capsule always gets the same reruns, so trying again cannot turn a no into a yes. You can
pass several capsules at once, and FaultLine then corrects for having tried many. The exact rule is in
[How FaultLine decides](../../concepts/how-faultline-decides/).

## Find the cause

```bash
faultline minimize <capsule>
```

FaultLine tries to make the failure simpler, in two steps:

1. **Remove.** It sets one changed setting back to normal at a time. If the failure stays, that setting did not matter.
2. **Shrink.** For the settings that are left, it looks for a milder value that still fails.

The result is saved as a new capsule, and confirmed again with new reruns.

:::note[It only tests what you changed]
FaultLine looks for the cause among the settings that were changed when the failure was captured, such as
`-p light=0.08`. It cannot discover a cause outside that list, such as a slippery floor. If the scene was not changed at
all, it reports that the starting scene alone is enough to cause the failure.
:::

So capture with the conditions that you suspect. Your stack
[lists what can be changed](../connect-your-stack/#let-faultline-change-the-scene).

`minimize` uses at most 200 reruns. On a slow stack, set a smaller `--budget`.

## Give it a name

```bash
faultline promote <capsule> --name dim-light
```

This keeps the failure as a regression case. Use the smaller capsule from `minimize` if there is one. The name works
wherever a command wants a capsule.

To stop using a capsule or a case, say why:

```bash
faultline retire <capsule> --reason "covered by dim-light"
```

Next: [prepare training data](../prepare-training-data/).
