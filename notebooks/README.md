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
| *(added with the LIBERO and SmolVLA adapters)* | | |

Open a notebook in Colab with
`https://colab.research.google.com/github/SabariIyyappan/FaultLine/blob/main/notebooks/colab/<name>.ipynb`.
