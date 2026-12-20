"""On-disk failure capsules: atomic writing and verified, safe loading (ADR 0003).

Layout of a capsule directory named by its ID::

    <capsule-id>/
      manifest.json         identity, provenance, recipe, capabilities, artifact hashes
      steps.parquet         env-side step records
      inference.parquet     policy-side inference records
      arrays/<group>.npz    snapshots, observations, stochastic inputs (pickle-free)
      media/<name>          optional video and frames
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from numpy.typing import NDArray
from pydantic import ValidationError

from faultline.ids import canonical_json, content_id, is_capsule_id, sha256_file
from faultline.schema import (
    ArtifactRef,
    ArtifactRole,
    CapsuleManifest,
    InferenceRecord,
    StepRecord,
)
from faultline.store.errors import CapsuleIntegrityError
from faultline.store.npz import read_npz, write_npz
from faultline.store.tables import read_inference, read_steps, write_inference, write_steps

MANIFEST = "manifest.json"
STEPS = "steps.parquet"
INFERENCE = "inference.parquet"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _empty_arrays() -> dict[str, Mapping[str, NDArray[Any]]]:
    return {}


def _empty_media() -> dict[str, bytes]:
    return {}


@dataclass(frozen=True)
class CapsuleDraft:
    """Everything needed to write a capsule. ``manifest.artifacts`` must be empty."""

    manifest: CapsuleManifest
    steps: Sequence[StepRecord] = ()
    inference: Sequence[InferenceRecord] = ()
    arrays: Mapping[str, Mapping[str, NDArray[Any]]] = field(default_factory=_empty_arrays)
    """Array groups: ``{group: {name: array}}``, one ``arrays/<group>.npz`` per group."""
    media: Mapping[str, bytes] = field(default_factory=_empty_media)


class InvalidNameError(ValueError):
    """A name that cannot safely become part of a file name."""


def _check_name(kind: str, name: str) -> str:
    if not _NAME_RE.match(name):
        raise InvalidNameError(
            f"invalid {kind} name {name!r}: use only letters, digits, '.', '_', and '-' in the "
            "names of snapshot values, observations, and channels"
        )
    return name


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _artifact(root: Path, relative: str, role: ArtifactRole, media_type: str | None) -> ArtifactRef:
    path = root / relative
    _fsync(path)
    return ArtifactRef(
        path=relative,
        sha256=sha256_file(path),
        size=path.stat().st_size,
        role=role,
        media_type=media_type,
    )


def _manifest_bytes(manifest: CapsuleManifest) -> bytes:
    data = json.loads(canonical_json(manifest))
    return (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def write_capsule(capsules_dir: Path, draft: CapsuleDraft) -> LoadedCapsule:
    """Atomically write ``draft`` under ``capsules_dir``. Idempotent for identical evidence."""
    if draft.manifest.artifacts:
        raise ValueError("draft manifest must not list artifacts; they are computed on write")
    capsules_dir.mkdir(parents=True, exist_ok=True)
    staging = capsules_dir / f".staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        refs: list[ArtifactRef] = []
        if draft.steps:
            write_steps(staging / STEPS, draft.steps)
            refs.append(
                _artifact(staging, STEPS, ArtifactRole.STEPS, "application/vnd.apache.parquet")
            )
        if draft.inference:
            write_inference(staging / INFERENCE, draft.inference)
            refs.append(
                _artifact(
                    staging, INFERENCE, ArtifactRole.INFERENCE, "application/vnd.apache.parquet"
                )
            )
        if draft.arrays:
            (staging / "arrays").mkdir()
            for group, arrays in draft.arrays.items():
                for name in arrays:
                    _check_name("array", name)
                relative = f"arrays/{_check_name('array group', group)}.npz"
                write_npz(staging / relative, arrays)
                refs.append(_artifact(staging, relative, ArtifactRole.STATE, "application/x-npz"))
        if draft.media:
            (staging / "media").mkdir()
            for name, payload in draft.media.items():
                relative = f"media/{_check_name('media', name)}"
                (staging / relative).write_bytes(payload)
                refs.append(_artifact(staging, relative, ArtifactRole.MEDIA, None))

        data = draft.manifest.model_dump(mode="json")
        data["artifacts"] = [
            ref.model_dump(mode="json") for ref in sorted(refs, key=lambda r: r.path)
        ]
        manifest = CapsuleManifest.model_validate(data)
        (staging / MANIFEST).write_bytes(_manifest_bytes(manifest))
        _fsync(staging / MANIFEST)

        capsule_id = content_id(manifest)
        final = capsules_dir / capsule_id
        if final.exists():
            return read_capsule(final)
        try:
            staging.rename(final)
        except OSError:
            if final.exists():  # a concurrent writer stored the same evidence first
                return read_capsule(final)
            raise
        _fsync(capsules_dir)
        return read_capsule(final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _safe_member(root: Path, relative: str) -> Path:
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts or not posix.parts:
        raise CapsuleIntegrityError(f"artifact path escapes the capsule: {relative!r}")
    candidate = root.joinpath(*posix.parts)
    # Reject symlinks anywhere along the path, then confirm containment after resolution.
    current = root
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise CapsuleIntegrityError(f"artifact path contains a symlink: {relative!r}")
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise CapsuleIntegrityError(f"artifact path escapes the capsule: {relative!r}")
    return candidate


def read_capsule(path: Path, *, verify: bool = True) -> LoadedCapsule:
    """Load a capsule, verifying its manifest, ID, and every artifact checksum.

    Raises :class:`CapsuleIntegrityError` for anything tampered, corrupted, or unsafe.
    """
    manifest_path = path / MANIFEST
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise CapsuleIntegrityError(f"{path}: missing or unsafe {MANIFEST}")
    if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        raise CapsuleIntegrityError(f"{path}: manifest exceeds {MAX_MANIFEST_BYTES} bytes")
    try:
        manifest = CapsuleManifest.model_validate_json(manifest_path.read_bytes())
    except ValidationError as exc:
        raise CapsuleIntegrityError(f"{path}: invalid manifest: {exc}") from exc

    capsule_id = content_id(manifest)
    if is_capsule_id(path.name) and path.name != capsule_id:
        raise CapsuleIntegrityError(f"{path}: manifest does not match capsule ID")

    for ref in manifest.artifacts:
        member = _safe_member(path, ref.path)
        if not verify:
            continue
        if not member.is_file():
            raise CapsuleIntegrityError(f"{path}: missing artifact {ref.path!r}")
        if member.stat().st_size != ref.size or sha256_file(member) != ref.sha256:
            raise CapsuleIntegrityError(f"{path}: checksum mismatch for {ref.path!r}")
    return LoadedCapsule(capsule_id=capsule_id, path=path, manifest=manifest)


@dataclass(frozen=True)
class LoadedCapsule:
    """A verified capsule on disk. Data is read lazily."""

    capsule_id: str
    path: Path
    manifest: CapsuleManifest

    def _member(self, relative: str) -> Path | None:
        if not any(ref.path == relative for ref in self.manifest.artifacts):
            return None
        return _safe_member(self.path, relative)

    def steps(self) -> list[StepRecord]:
        member = self._member(STEPS)
        return read_steps(member) if member else []

    def inference(self) -> list[InferenceRecord]:
        member = self._member(INFERENCE)
        return read_inference(member) if member else []

    def array_groups(self) -> list[str]:
        return sorted(
            PurePosixPath(ref.path).stem
            for ref in self.manifest.artifacts
            if ref.role is ArtifactRole.STATE
        )

    def arrays(self, group: str) -> dict[str, NDArray[Any]]:
        member = self._member(f"arrays/{group}.npz")
        if member is None:
            raise KeyError(group)
        return read_npz(member)

    def media_path(self, name: str) -> Path:
        member = self._member(f"media/{name}")
        if member is None:
            raise KeyError(name)
        return member
