# ADR 0013: Failure modes beyond how the episode ended

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

Every failure FaultLine has captured on a real stack is a timeout, which says that a task was not
finished but not why. Oracles can name more, but only capture asks them. Replay, rerun, diagnosis,
baselines, and validation compare the termination reason, so a dropped object would be reproduced by
any other timeout and judged against the rate of all timeouts.

## Decision

**The oracle that flagged a failure also judges its reruns.** The capsule already stores the oracle
and its failure mode. Replay, rerun, `diff`, and `validate` run that oracle live and ask for the same
mode. Older capsules were flagged by `task_outcome`, whose mode is the termination reason, so their
results do not change.

**Where this is not possible,** the termination reason is compared as before: the stack does not have
the oracle, or a ring buffer trimmed the start and the event may lie before the recording. `validate`
refuses a capsule whose oracle the stack does not have.

**Success stays the environment's decision.** Oracles explain failed episodes. An object dropped in an
episode that still succeeds is not a failure.

**Baselines count modes separately.** One episode can time out and drop an object, so mode counts may
overlap. `Baseline` gains `failed`, the number of failed episodes, and `oracles`, the oracles that were
asked. A baseline that did not ask a capsule's oracle does not apply to it: a zero would only mean
that nobody looked. An oracle whose definition changes needs a new name.

**Dropped object.** `DroppedObjectOracle` uses only object, gripper, and finger positions:

- *held:* raised at least 3 cm above its first height, with its distance to the gripper steady (within
  1 cm over 5 steps) and at most 20 cm. It stays held while that distance is steady;
- *dropped:* within 20 steps of the last held step, the distance has changed by at least 3 cm and the
  object is at least 3 cm lower, while the fingers have not opened by 8 mm or more.

Setting an object down is not a drop, because it does not fall after leaving the gripper. Letting go
is not one either, even from a height: that is how a robot puts something into a basket. Letting go in
the wrong place is a different failure, which stays a `timeout`. The adapter supplies the positions; LIBERO
reads them from the recorded `sim_qpos`, so the capsule format does not change.

## Alternatives considered

- **Judging recorded traces instead of live steps:** works on old capsules, but an oracle may need
  data that is not recorded.
- **Contacts between fingers and object:** closer to what "held" means, but simulator-specific and not
  recorded. On the drift bench's 12 LIBERO failures the oracle finds one drop. Contacts and camera
  frames confirm it: both fingers lift a mug 5 cm, lose it, and it falls. robosuite's own grasp check
  misses it, because it counts only the finger pads.
- **Ending the episode at a drop:** would change the evaluation, and policies do recover.

## Correction before any validation run

The first version also counted deliberate releases. In a pilot on two basket tasks it flagged four
failures, and camera frames showed that three were releases into the basket. The fingers opened by
10, 12, and 28 mm there, and by at most 4 mm in the two real drops known at the time. The 8 mm limit
was chosen from these five cases, so drops found later are checked against camera frames.

## Consequences

- New LIBERO captures of a drop have the mode `dropped_object` instead of `timeout`.
- A drop needs its own clean rate, which is lower than that of all timeouts, so a recurring drop is
  easier to confirm.
- The thresholds are for tabletop objects and are fixed before the validation runs.
