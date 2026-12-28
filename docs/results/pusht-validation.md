# Validating PushT failures: results

**None of the three captured failures was confirmed.** Two were rejected and one is flaky. The rule,
capsules, and sample sizes were committed first, in the [protocol](pusht-validation-protocol.md) and
[ADR 0012](../adr/0012-validation-rule.md).

- **Stack:** `pusht`, policy `lerobot/diffusion_pusht` at `046fc28`, simulator `gym_pusht/PushT-v0`
- **Date:** 2026-12-24 · **Hardware:** Apple M5 Mac, model on `mps` · **Code:** commit `05d8f31`
- **Raw results:** [`baseline.json`](pusht-validation/baseline.json),
  [`reports.json`](pusht-validation/reports.json)

## Baseline

The policy failed 26 of 50 clean episodes (52%), all by timeout. The bar for a captured failure is
65.2%, the upper end of the baseline's 95% interval, which is higher than the rate plus 10 points.

## Verdicts

| Capsule | Failed again | Rate (95% CI) | Verdict |
| --- | --- | --- | --- |
| `a507d0c65170` (seed 0) | 14 of 40 | 35% (22-50%) | Rejected |
| `5917f862dac7` (seed 1) | 34 of 40 | 85% (71-93%) | Flaky |
| `4b6ef5df4de0` (seed 3) | 6 of 20 | 30% (15-52%) | Rejected |

- **Rejected** means not worse than normal for this task. The recorded failures did happen, but their
  starting scenes do not fail more often than others.
- **The flaky one is close.** Its corrected p-value is 0.0188. Alone it would have passed at 0.05, but
  as the best of three it needed 0.0167. It may be a harder starting scene; this run does not
  establish that.

## What this shows

- **One failure says little about a policy that fails half the time.** Repairing all three would have
  meant working on at least two ordinary failures.
- **Early counts mislead.** `a507d0c65170` failed 4 of its first 5 reruns and 14 of 40 overall.

## A gap this run exposed

`faultline validate` accepted a flaky capsule again. Validated alone, `5917f862dac7` would have reused
the same 40 attempts without the correction for three, and passed. Flaky is now a final verdict, and
the ADR says so. The verdicts above were not affected.

## Limits

- Three capsules from one policy and one task, all timeouts, without perturbations.
- With a clean failure rate this high, the test finds only strongly elevated failures.
- No capsule was confirmed, so this run does not show a confirmation on a real stack. So far only the
  toy stack does.
