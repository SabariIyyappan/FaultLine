# Notebooks

Runnable walkthroughs and experiment runs for FaultLine on hardware a laptop does not have,
mainly GPU stacks on Google Colab.

## Rules

Notebooks are clients of the product, not part of it:

- **No product logic.** A notebook installs FaultLine and calls its CLI or Python API. Anything a
  notebook needs that FaultLine does not provide goes into a package, with tests, first. Every
  notebook step can also be run from a terminal.
- **Pinned.** Each notebook installs FaultLine at an explicit git ref (a release tag or commit), set
  in its first code cell, so a result maps to exact code.
- **Outputs stripped.** Committed notebooks carry no outputs or Colab provenance metadata. The
  pre-commit hook strips them and CI rejects notebooks that still have them.
- **Results are published, not left in cells.** Numbers that back a claim are written as JSON and
  committed to [`docs/results`](../docs/results) with a short write-up.
- **Not shipped.** `notebooks/` is outside `packages/`, so nothing here is in any wheel.

## Colab

| Notebook | What it does | Runtime |
| --- | --- | --- |
| [`01_libero_smolvla_quickstart`](colab/01_libero_smolvla_quickstart.ipynb) | Adapter check, calibration, capture under a camera shift, then replay, rerun, and diff of one SmolVLA failure | GPU, ~20–30 min on a T4 |
| [`02_libero_smolvla_reproduction`](colab/02_libero_smolvla_reproduction.ipynb) | Headline experiment: capsule vs seed-only reproduction, clean and discovery pools reported separately | GPU, several hours; resumable within one runtime |
| [`07_pusht_speed_test`](colab/07_pusht_speed_test.ipynb) | Times training and batched testing on PushT, to choose a GPU before a long run | GPU, ~10 min |
| [`08_pusht_data_comparison`](colab/08_pusht_data_comparison.ipynb) | FaultLine's training data against the same amount of ordinary data | T4, 7–8 hours; resumable |

The notebooks are generated with `nbformat`, so to change one, edit the notebook itself and let the
pre-commit hook strip it.

Open a notebook in Colab with
`https://colab.research.google.com/github/SabariIyyappan/FaultLine/blob/main/notebooks/colab/<name>.ipynb`.
