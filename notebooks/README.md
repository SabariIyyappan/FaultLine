# Notebooks

| Notebook | What it does | Runtime |
| --- | --- | --- |
| [`01_libero_smolvla_quickstart`](colab/01_libero_smolvla_quickstart.ipynb) ([open in Colab](https://colab.research.google.com/github/SabariIyyappan/FaultLine/blob/main/notebooks/colab/01_libero_smolvla_quickstart.ipynb)) | Checks the SmolVLA and LIBERO stack, captures failures under a camera shift, then replays, reruns, and compares one | GPU, 20–30 min on a T4 |

The notebooks behind our published [results](../docs/results) are in
[v0.3.0](https://github.com/SabariIyyappan/FaultLine/tree/v0.3.0/notebooks/colab).

## Adding one

- **For users:** a notebook shows how to use FaultLine on hardware that a laptop does not have.
- **No product logic:** it only calls the command line or the Python API.
- **No outputs:** the pre-commit hook strips them, and CI checks.
