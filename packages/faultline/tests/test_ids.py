from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from faultline.ids import (
    canonical_json,
    content_id,
    is_capsule_id,
    sha256_bytes,
    sha256_file,
    validate_alias,
)
from faultline.schema import CapsuleManifest, PerturbationPoint, PerturbationValue


def test_content_id_is_stable_and_hex(manifest: CapsuleManifest) -> None:
    first = content_id(manifest)
    assert first == content_id(CapsuleManifest.model_validate_json(manifest.model_dump_json()))
    assert is_capsule_id(first)


def test_content_id_changes_with_evidence(manifest: CapsuleManifest) -> None:
    changed = manifest.model_copy(update={"captured_at": "2026-12-18T00:00:00Z"})
    assert content_id(changed) != content_id(manifest)


def test_canonical_json_sorts_keys() -> None:
    a = PerturbationPoint(values={"b": 1.0, "a": 2.0})
    b = PerturbationPoint(values={"a": 2.0, "b": 1.0})
    assert canonical_json(a) == canonical_json(b) == b'{"values":{"a":2.0,"b":1.0}}'


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError, match="JSON compliant"):
        canonical_json(PerturbationPoint(values={"a": float("nan")}))


@given(
    st.dictionaries(
        st.text(min_size=1, max_size=8), st.floats(allow_nan=False, allow_infinity=False)
    )
)
def test_content_id_independent_of_insertion_order(raw: dict[str, float]) -> None:
    values: dict[str, PerturbationValue] = dict(raw)
    forward = PerturbationPoint(values=values)
    backward = PerturbationPoint(values=dict(reversed(list(values.items()))))
    assert content_id(forward) == content_id(backward)


def test_sha256_file_matches_bytes(tmp_path: Path) -> None:
    payload = b"faultline" * 100_000
    path = tmp_path / "blob"
    path.write_bytes(payload)
    assert sha256_file(path) == sha256_bytes(payload)


@pytest.mark.parametrize("alias", ["libero-spatial-t3-camera-001", "a", "x.y_z"])
def test_valid_aliases(alias: str) -> None:
    assert validate_alias(alias) == alias


@pytest.mark.parametrize("alias", ["", "Upper", "-lead", "has space", "a/b", "0" * 64])
def test_invalid_aliases(alias: str) -> None:
    with pytest.raises(ValueError, match="alias"):
        validate_alias(alias)
