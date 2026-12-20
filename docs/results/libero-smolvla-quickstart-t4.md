# First real-stack capsule: SmolVLA on LIBERO, Colab T4

- **Stack:** `libero-smolvla`, policy `lerobot/smolvla_libero`, suite `libero_spatial`, task 0
- **Code:** FaultLine `main` at `9d6db9d` · **Date:** 2026-12-18
- **Hardware:** Google Colab, Tesla T4, driver 580.82.07, Python 3.13, EGL rendering,
  deterministic GPU kernels requested
- **Source:** [`01_libero_smolvla_quickstart`](../../notebooks/colab/01_libero_smolvla_quickstart.ipynb).
  The executed notebook, with its outputs, is in git history at `cd07bd0`.

This is a bring-up check that FaultLine works on a real policy, simulator, and GPU. It is not the
headline capsule-versus-seed experiment, which is reported in
[`libero-smolvla-reproduction-seed0.md`](libero-smolvla-reproduction-seed0.md).

## Results

| Step | Result |
| --- | --- |
| Adapter check | 13 of 13 checks passed (report `bd7930360281`) |
| Calibration, 2 episodes | Noise floor 0 on all 10 channels, including images and model input |
| Capture, camera moved 10 cm in x and y | 18/20 episodes succeeded; 2 timeouts captured |
| Action replay of `aad8c8e41854` | Exact, 280/280 steps, zero error on every compared channel |
| Policy rerun, captured noise | Exact, 1/1 |
| Policy rerun, fresh noise | Same failure mode in 4/5 (95% CI 0.38–0.96) |
| Diff | Faithful: every channel within the calibrated tolerance |

## Reading the results

- **Exact replay holds on this GPU.** With captured noise, SmolVLA repeated the same failure on
  CUDA in a separate process on the same machine.
- **The failure is likely but not certain under fresh noise.** It recurred in 4 of 5 reruns.

## Limits

- One failure was replayed and rerun; the second captured failure was not evaluated.
- All runs used one machine. Replay across different GPUs or library versions is untested.
- The fresh-noise rerun was compared against an assumed 10% reference failure rate, not a measured
  one, so its `statistical_reproduction` label is provisional.
- No seed-only baseline was run, so this says nothing yet about capsules versus saved seeds.
