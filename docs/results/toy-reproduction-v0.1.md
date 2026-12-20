# Capsule vs seed-only reproduction on the toy MuJoCo stack

- **FaultLine:** 0.1.0.dev0 · **Stack:** `mujoco-toy` · **Date:** 2026-12-18
- **Command:**
  `faultline experiment reproduction --stack mujoco-toy --clean-episodes 200 --discovery-episodes 200 --attempts 20 --max-capsules 25 --out toy-reproduction-v0.1.json`
- **Raw results:** [`toy-reproduction-v0.1.json`](toy-reproduction-v0.1.json)
- **Hardware:** Apple M5 laptop CPU, about 4 minutes.

Protocol and assumptions follow plan section 22 and are recorded in the JSON report. "Reproduced"
means the same outcome and the same failure mode. Seed-only reruns restore the environment seed,
task, initial-state id, and perturbation, but not the policy's noise, the scene snapshot, or
per-step perturbation draws.

## Results

Reference (clean) failure rate: 3/200 = 1.5%.

| Pool | Failures | Evaluated | Action replay exact | Capsule (captured noise) | Seed-only | Capsule (fresh noise) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean evaluation | 3 / 200 | 3 | 3/3 | 3/3 | 0/60 (95% CI 0.00–0.06) | 0/60 |
| Random perturbation sweep | 180 / 200 | 25 | 25/25 | 25/25 | 450/500 (0.87–0.92) | 450/500 |

## Reading the results

- **Clean-evaluation failures are the "seed passes later" problem.** These are rare, noise-driven
  failures. Rerunning the saved seed never reproduced them in 60 attempts; the capsule reproduced
  every one exactly, down to every pixel.
- **Perturbation-sweep failures are mostly stable.** The condition itself breaks perception, so
  the failure recurs about 90% of the time even without the capsule, and all 25 evaluated
  capsules are statistically confirmed against the 1.5% reference rate. Reporting the pools
  separately keeps this from inflating or hiding the effect.
- **Uniform sampling is a poor failure finder here**: 90% of random points fail, so it mostly
  rediscovers the same strong failures. This motivates the boundary-focused discovery in plan
  section 8.

## Limits

- Toy stack only. It is fully deterministic on one machine, so exact replay is expected; real
  stacks (LIBERO, SmolVLA on GPU) are the real test (milestone M8).
- Three clean-pool failures is a small sample; the effect size is large but the interval is wide.
- The seed-only and fresh-noise arms use the same noise seeds. They are paired, not independent, so
  the matching columns are not separate evidence.
- All capsules share those seeds, and the pooled intervals treat every try as independent, so they
  may be too narrow. Later versions use separate seeds per failure.
