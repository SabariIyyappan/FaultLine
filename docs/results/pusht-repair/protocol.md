# One failure, from capture to verified fix: protocol

Committed before the runs it describes. Rules: [ADR 0012](../../adr/0012-validation-rule.md) (validation),
[ADR 0014](../../adr/0014-minimize-and-promote.md) (minimization), and
[ADR 0015](../../adr/0015-repair-plan-and-verification.md) (verification).

- **Question:** can FaultLine take a real policy from a captured failure to a checkpoint that no longer
  fails, with evidence at every step?
- **Stack:** `pusht`, `lerobot/diffusion_pusht` at `046fc28`, Apple M5 Mac, model on `mps`.
- **Perturbation:** the camera loses half its red (`red=0.5`) and is shifted by 4 pixels (`shift_x=4`). A
  pilot with 8 episodes each chose it: `red=0.5` failed 8, `blue=0.5` 7, `brightness=0.6` 5, and
  `shift_x=8` 2, against about half on clean scenes. We expect the shift to be irrelevant. Pilot seeds
  (500 to 507) are not used below.
- **Baseline:** the 50 clean episodes from the [validation run](../pusht-validation.md): 26 failed.

## Steps

1. **Capture** 4 episodes, seeds 100 to 103. The candidates are the first two failures.
2. **Validate** both together with the default rule.
3. **Minimize** the first confirmed candidate, by episode number: at most 160 reruns, 2 halvings. If its
   smaller condition is not confirmed, or it fails without any perturbation, use the other candidate.
4. **Promote** the smaller condition as `lost-red`.
5. **Plan** the repair:
   - training data may use `red` from 0.45 to 1.0 and nothing else;
   - held out: `red=0.35` (a stronger loss) and `blue=0.5` (another colour);
   - half of the training episodes are unchanged; 40 pairs per group.
6. **Prepare and train:** all 206 human demonstrations of `lerobot/pusht` at `7628202`, once unchanged and
   once with a random allowed loss of red. 3,000 steps, batch size 64, seed 0, LeRobot's default
   optimizer and schedule for this policy. One training run; the last checkpoint is used.
7. **Verify** with the default rule.

## Reporting

- Every step's outcome is published, including a stop. If no candidate reaches step 4, that is the result.
- If the repair is not verified, that is the result. A second attempt with other settings would be
  reported as a second attempt, next to the first.
- A run that breaks off continues with `--resume`. Training that breaks off starts again.
- **Expected:** the perturbed scenes improve to about the clean failure rate, not below it. The held-out
  colour may not improve.
