"""Content addressing for capsules and artifacts (plan section 4.2, ADR 0003).

A capsule ID is the SHA-256 of the canonical JSON encoding of its manifest. Because the manifest
references every artifact by SHA-256, identical evidence always yields the same ID and any change
to the evidence yields a different one.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, JsonValue

_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_CHUNK = 1 << 20


def canonical_json(model: BaseModel) -> bytes:
    """Deterministic JSON encoding: sorted keys, no whitespace, UTF-8, no NaN or infinity."""
    return _canonical(model.model_dump(mode="json"))


def _canonical(data: JsonValue) -> bytes:
    text = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return text.encode("utf-8")


def content_id(model: BaseModel) -> str:
    """SHA-256 hex digest of the canonical encoding of ``model``."""
    return hashlib.sha256(canonical_json(model)).hexdigest()


def stored_id(text: str) -> str:
    """The ``content_id`` of a record as it was saved.

    Loading a record fills in fields that were added to its contract later, so the ID of the loaded
    record can differ from the one it was saved under.
    """
    return sha256_bytes(_canonical(json.loads(text)))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_capsule_id(value: str) -> bool:
    return bool(_ID_RE.match(value))


def validate_alias(alias: str) -> str:
    """Return ``alias`` if it is a valid human-readable capsule alias, else raise ``ValueError``.

    Aliases are lowercase, start with a letter or digit, may contain ``.``, ``_`` and ``-``, are at
    most 128 characters, and can never be mistaken for a capsule ID.
    """
    if not _ALIAS_RE.match(alias) or is_capsule_id(alias):
        raise ValueError(f"invalid capsule alias: {alias!r}")
    return alias


def short_id(capsule_id: str, length: int = 12) -> str:
    """Abbreviated ID for display only. Never use it as a key."""
    return capsule_id[:length]
