"""Deterministic, pickle-free ``.npz`` encoding.

``numpy.savez`` stamps archive members with the current time, so identical arrays would produce
different bytes and different capsule IDs. This writer uses a fixed timestamp and refuses object
arrays, which could only be loaded with pickle.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faultline.store.errors import CapsuleIntegrityError

_FIXED_DATE = (1980, 1, 1, 0, 0, 0)


def write_npz(path: Path, arrays: Mapping[str, NDArray[Any]]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(arrays):
            array = np.asarray(arrays[name], order="C")  # unlike ascontiguousarray, keeps 0-d
            if array.dtype.hasobject:
                raise TypeError(f"array {name!r} has an object dtype and cannot be stored safely")
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, buffer.getvalue())


def read_npz(path: Path) -> dict[str, NDArray[Any]]:
    try:
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}
    except ValueError as exc:  # raised by numpy for object arrays when pickle is disallowed
        raise CapsuleIntegrityError(f"{path.name}: refusing to load pickled data") from exc
