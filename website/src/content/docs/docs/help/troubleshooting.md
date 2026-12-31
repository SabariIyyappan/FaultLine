---
title: Troubleshooting
description: Common messages and problems, what they mean, and what to do.
---

## Installing

**`faultline` has no command `capture`, or looks like another tool.** You have the unrelated project of that name from
PyPI. Remove it with `pip uninstall faultline`, then [install from GitHub](../../install/).

**`Stack '…' is not installed`.** The stack's package is not in this Python environment. The message lists the ones
that are. Activate the right environment, or [install the stack](../../reference/stacks/).

**MuJoCo fails with an error about OpenGL or a display.** On Linux without a screen, install the graphics libraries and
set `MUJOCO_GL=egl`, as described under [Install](../../install/#on-linux-without-a-display).

## Replaying is not possible

**`no simulator snapshot was recorded`.** The capsule comes from a loop that recorded only observations and actions. It
can be inspected, not replayed. [Connect your stack](../../guides/connect-your-stack/) and record new episodes with
`snapshot`.

**`the policy noise was not recorded`.** Without it, the policy cannot repeat its actions. Pass `noise` to the recorder,
or measure how often the failure happens with `faultline rerun <capsule> --fresh-noise -n 20`.

**`CapsuleNotFoundError`.** No capsule in this store has that ID or name. Check with `faultline list`. If your capsules
are in another folder, pass `--store` or set `FAULTLINE_STORE`. An ID needs at least six characters.

## A rerun gives another result

Run `faultline diff <capsule>`. It names the [first place that differs](../../guides/replay-and-diagnose/#find-what-changed).
Common causes are another checkpoint, another library version, or a `reset` that keeps something from the last episode.

If only tiny differences are reported, such as `1e-7`, run `faultline calibrate --stack <name>` first.

## Confirming a failure

**`no baseline for '…'`.** `validate` needs to know how often the policy normally fails. Run
`faultline baseline --stack <name>`.

**My failure is `rejected`.** The policy fails about as often without the change. The failure did happen, but its
condition is not the reason.

**My failure is `flaky`.** Even 40 reruns were not clear. Capture again with a stronger change.

**`it is …, not confirmed`.** `promote` accepts only confirmed failures. Run `validate` first. If `minimize` found a
smaller condition, promote that capsule instead.

## Preparing data and comparing

**`fails without a perturbation, so it needs demonstrations of its own scene`.** The scene was not changed when it failed,
so there is nothing to copy into your demonstrations. Record new ones that start from that scene.

**`does not say where its demonstrations are`.** Your stack needs a small class that writes them. See
[Prepare training data](../../guides/prepare-training-data/#2-say-how-to-write-your-demonstrations).

**A value is `out of bounds for axis`.** It lies outside the limits your stack sets for that setting.

**`its policy must read FAULTLINE_POLICY_CHECKPOINT`.** The stack loaded its usual checkpoint instead of the one you
asked for, so the test would have been meaningless. Load the checkpoint
[named in that variable](../../guides/connect-your-stack/#load-another-checkpoint).

**The gate says `cannot tell`.** Look at the line that says so. If no fix is accepted yet, run `accept`. If a case is
undecided, the fix probably helped only a little.

**A long run was interrupted.** Run the same command again with `--resume`. Finished episodes are kept.

## The adapter check fails

Each failed check has its usual causes in [this table](../../guides/connect-your-stack/#check-what-your-stack-supports).

## Still stuck?

[Open an issue](https://github.com/SabariIyyappan/FaultLine/issues) with the command, the full message, and the output of
`faultline version`. Do not attach capsules that show things you want to keep private.
