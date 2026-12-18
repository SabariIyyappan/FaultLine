"""Array helpers shared by capture and replay."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from faultline.adapters import Array

INLINE_LIMIT = 1024
"""Channels with at most this many numeric values are stored inline in records."""


def is_inline(value: Array) -> bool:
    """Whether a channel value is small and numeric enough to live inline in a record."""
    array = np.asarray(value)
    return array.size <= INLINE_LIMIT and array.dtype.kind in "biuf"


def flatten(value: Array) -> tuple[float, ...]:
    return tuple(float(v) for v in np.asarray(value, dtype=np.float64).ravel())


def as_rows(chunk: Array) -> NDArray[np.float64]:
    """View an action chunk as ``(n, action_dim)``."""
    array: NDArray[np.float64] = np.asarray(chunk, dtype=np.float64)
    if array.ndim == 1:
        return array[np.newaxis, :]
    return array
