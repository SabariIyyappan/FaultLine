# Capsule vs seed-only reproduction: SmolVLA on LIBERO, Colab T4

- **Stack:** `libero-smolvla`, policy `lerobot/smolvla_libero`, suite `libero_10`, task 4
- **Code:** FaultLine `4ad819d` · **Date:** 2026-12-19 · **Hardware:** Google Colab, Tesla T4
- **Source:** [`02_libero_smolvla_reproduction`](https://github.com/SabariIyyappan/FaultLine/blob/v0.3.0/notebooks/colab/02_libero_smolvla_reproduction.ipynb)
- **Settings:** 50 clean and 30 discovery episodes, 5 attempts, at most 10 capsules per pool, seed 0
- **Raw results:** [`results.json`](libero-smolvla-reproduction-seed0/results.json)

"Reproduced" means the same outcome and the same failure mode. Seed-only reruns restore the
environment seed, task, initial-state id, and perturbation, but not the policy's noise.

## Results

Adapter check before the run: 13 of 13 checks passed (report `201fc81fec71`), including exact
snapshot restore, deterministic physics, and deterministic inference.

Reference (clean) failure rate: 18/50 = 36%. Every evaluated failure was a timeout.

| Pool | Failures | Evaluated | Action replay exact | Capsule (captured noise) | Seed-only | Capsule (fresh noise) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean evaluation | 18 / 50 | 10 | 10/10 | 10/10 | 38/50 (76%) | 38/50 |
| Random perturbation sweep | 22 / 30 | 10 | 10/10 | 10/10 | 50/50 | 50/50 |

The 95% Wilson interval for 10/10 is 0.72–1.00. For the clean seed-only rate, resampling whole
capsules gives about 0.56–0.94. The report's narrower 0.63–0.86 treats all 50 tries as independent,
but tries of the same failure are related.

Seed-only hits out of 5 for the ten clean capsules, in report order: 4, 3, 5, 4, 1, 5, 1, 5, 5, 5.

## Reading the results

- **Capsules replayed exactly on a real policy and GPU.** All 20 evaluated failures were exact, both
  from recorded actions and with the policy acting on its captured noise.
- **Saved seeds were unreliable for half of the clean failures.** Five of ten recurred in every
  seed-only try; the other five missed at least once, and two recurred in only 1 of 5.
- **The advantage is smaller than on the toy stack**, where seed-only never reproduced a clean
  failure. This task fails often, so many failures recur whatever the noise.
- **For perturbation-sweep failures, capsules showed no advantage in recurrence.** All of them came
  back from the seed and perturbation alone.

## Limits

- **The seed-only and fresh-noise arms are paired, not independent.** Both use the same noise seeds,
  and their counts match for every capsule. The fresh-noise column is therefore not separate
  evidence. The match suggests that the scene snapshot added nothing here beyond the saved seed and
  initial state; the difference came from the captured noise.
- **The same 5 noise seeds are used for every capsule**, so tries may also be correlated across
  capsules. The scenes differ, so the effect may be small, but this report has only totals and
  cannot show it. Later versions use separate seeds per failure and record every try.
- Captured-noise reruns had one attempt per capsule, against five for the other arms.
- The evaluated capsules are the first 10 failures in each pool, not a random sample.
- One task, one policy, one seed, and one machine. Replay across GPUs or library versions is
  untested.
- With timeouts as the only failure mode, matching the mode adds little beyond "failed again".
- The adapter check's JSON report was not saved; its result above comes from the notebook's printed
  output.
