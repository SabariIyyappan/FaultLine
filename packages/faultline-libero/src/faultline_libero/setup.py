"""Make LIBERO importable non-interactively and load its benchmark assets."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

CONFIG_KEYS = ("benchmark_root", "bddl_files", "init_states", "datasets", "assets")


def libero_config_file() -> Path:
    root = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    return root / "config.yaml"


def ensure_libero_config() -> Path:
    """Write LIBERO's default config if missing.

    On first import, ``libero.libero`` asks an interactive question when its config file does not
    exist, which hangs notebooks and CI. Writing the same defaults it would choose avoids that.
    """
    config = libero_config_file()
    if config.exists():
        return config
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("LIBERO is not installed; pip install hf-libero")
    root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    paths = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "datasets": root.parent / "datasets",
        "assets": root / "assets",
    }
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("".join(f"{key}: {paths[key]}\n" for key in CONFIG_KEYS), encoding="utf-8")
    return config


def load_initial_states(path: Path) -> NDArray[Any]:
    """Load a task's initial states.

    Prefers a converted ``.npy`` next to the file. The original LIBERO assets are torch pickles that
    ship inside the installed benchmark package; they are trusted as part of that package, unlike
    capsules, which FaultLine never unpickles.
    """
    portable = path.with_suffix(path.suffix + ".npy")
    if portable.exists():
        return np.load(portable, allow_pickle=False)
    import torch

    return np.asarray(torch.load(path, weights_only=False))  # nosec B614: benchmark asset
