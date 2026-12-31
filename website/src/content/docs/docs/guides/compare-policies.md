---
title: Compare two policies
description: Run the old and the new checkpoint on the same episodes, see both side by side, and decide.
---

You have a [plan](../prepare-training-data/#1-choose-what-to-cover) and a new checkpoint. It does not matter how you
trained it.

## Run both on the same episodes

```bash
faultline verify plan.json --checkpoint checkpoints/new
```

Both policies get the same scenes and the same noise, so only the policy differs. There are four groups of episodes:

| Group | Scene | It answers |
| --- | --- | --- |
| `capsule` | The failure itself | Is this failure fixed? |
| `region` | The same change, in other scenes | Is it fixed beyond that one scene? |
| `held-out` | Conditions you kept out of training | Does the fix carry over? |
| `clean` | Normal scenes | Did anything get worse? |

Each group has 40 pairs of episodes, unless you chose another number with `repair plan --episodes`. On a slow stack
this can take hours. `--resume` continues an interrupted run.

## Read the result

```text
  capsule 54b70dc4ff8f     failed  40 -> 0   of 40  clearly better  (change -100%, 95% CI -100% to -87%)
  clean                    failed   0 -> 1   of 40  not clear  (change +2%, 95% CI -4% to +9%)
                           newly broken: episodes 12
```

- **failed 40 -> 0:** the old policy failed 40 times, the new one never.
- **clearly better, clearly worse, not clear:** whether the difference is more than chance.
- **95% CI:** the range the true change probably lies in. Look at the bad end of the clean group: here, normal episodes
  could be up to 9 points worse without this test noticing.
- **fixed, newly broken:** the episodes to look at.

"Not clear" does not mean "the same". For a narrower range, plan more episodes.

`--out report.json` saves everything as JSON.

## Decide

FaultLine gives no verdict, because only you know what your robot can tolerate. If the new policy is good enough, record
it:

```bash
faultline accept dim-light --note "Clean loss within what we allow"
```

FaultLine refuses if the new policy did not fail less often on this case, and warns if the improvement may be chance.
From now on, [the gate](../gate-in-ci/) guards this fix.

Not good enough? Train again and run `verify` with the next checkpoint. The case stays open.
