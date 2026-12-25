# Dropped objects on LIBERO: protocol

Committed before the runs it describes. The oracle and the comparison of failure modes are defined in
[ADR 0013](../adr/0013-failure-modes-beyond-the-outcome.md), the decision rule in
[ADR 0012](../adr/0012-validation-rule.md).

- **Questions:** can FaultLine capture, replay, and validate a failure other than a timeout, on two real
  tasks? Are the drops it reports real?
- **Stack:** `libero-smolvla`, suite `libero_10`, model on `mps`, Apple M5 Mac.
- **Tasks and conditions:** task 1 with the camera moved 10 cm in x and y, and task 7 without a
  perturbation. A pilot chose them: they are the first two in which the corrected oracle found a drop.
  The pilot ran 3 clean and 3 camera-shifted episodes on each of tasks 4, 0, 1, 2, 3, 5, 6, and 7, and
  was then stopped. Its episodes are not used below.
- **Baseline:** 40 clean episodes per task, seeds from 1,000,000, with all oracles.
- **Capture:** 30 episodes per task, seeds 0 to 29, initial states 10 to 39, which the pilot did not use.
- **Capsules:** the first two drops per task, by episode number, or all if there are fewer.
- **Replay:** action replay and a rerun with captured noise, once each.
- **Validation:** the default rule, with Benjamini-Hochberg over the capsules of one task.
- **Are they real:** every reported drop is checked by finger contacts and camera frames, and wrong ones
  are reported.
- **Expected:** drops replay exactly. Some may not validate: on a clean scene, a drop may be chance.
- **Reporting:** every count and verdict is published. A run that breaks off continues with `--resume`;
  an interrupted capture starts again from its first episode.
