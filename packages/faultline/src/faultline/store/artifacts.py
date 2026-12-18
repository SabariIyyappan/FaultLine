"""Local filesystem implementation of the :class:`~faultline.adapters.ArtifactStore` protocol."""

from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath


class LocalArtifactStore:
    """Stores artifacts under a root directory, addressed by POSIX-style keys."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        posix = PurePosixPath(key)
        if not key or posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"invalid artifact key: {key!r}")
        return self.root.joinpath(*posix.parts)

    def put(self, local_path: Path, key: str) -> str:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f".{target.name}.partial")
        if local_path.is_dir():
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(local_path, staging)
            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
        else:
            shutil.copyfile(local_path, staging)
            staging.replace(target)  # atomic on POSIX
        return target.resolve().as_uri()

    def get(self, key: str, destination: Path) -> Path:
        source = self._path(key)
        if not source.exists():
            raise FileNotFoundError(key)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        return destination

    def exists(self, key: str) -> bool:
        return self._path(key).exists()
