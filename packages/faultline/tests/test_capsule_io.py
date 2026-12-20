from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from faultline.ids import content_id
from faultline.schema import CapsuleManifest, InferenceRecord, JoinKey, StepRecord
from faultline.store.capsule import CapsuleDraft, read_capsule, write_capsule
from faultline.store.errors import CapsuleIntegrityError
from faultline.store.npz import read_npz, write_npz


def _key(step: int) -> JoinKey:
    return JoinKey(eval_id="e", episode_id="ep", step=step, chunk_index=step // 4, seq=step)


@pytest.fixture
def draft(manifest: CapsuleManifest) -> CapsuleDraft:
    steps = [
        StepRecord(
            key=_key(i),
            executed_action=(0.1 * i, -0.2),
            channels={"qpos": (float(i), 1.0)},
            perturbation_draws=(0.5,),
            done=i == 7,
        )
        for i in range(8)
    ]
    inference = [
        InferenceRecord(
            key=_key(i),
            stochastic_input_ref=f"noise.{i}",
            predicted_chunk=((0.0, 1.0), (2.0, 3.0)),
            channels={"model_input": (1.0, 2.0, 3.0)},
        )
        for i in (0, 4)
    ]
    arrays = {
        "stochastic": {"noise.0": np.ones((2, 2)), "noise.4": np.zeros((2, 2))},
        "snapshots": {"initial.qpos": np.arange(5, dtype=np.float64)},
    }
    return CapsuleDraft(
        manifest=manifest,
        steps=steps,
        inference=inference,
        arrays=arrays,
        media={"frame.png": b"\x89PNG fake"},
    )


def test_round_trip(tmp_path: Path, draft: CapsuleDraft) -> None:
    capsule = write_capsule(tmp_path, draft)
    assert capsule.path.name == capsule.capsule_id == content_id(capsule.manifest)
    assert capsule.steps() == list(draft.steps)
    assert capsule.inference() == list(draft.inference)
    assert capsule.array_groups() == ["snapshots", "stochastic"]
    np.testing.assert_array_equal(capsule.arrays("stochastic")["noise.0"], np.ones((2, 2)))
    assert capsule.media_path("frame.png").read_bytes() == b"\x89PNG fake"
    assert not list(tmp_path.glob(".staging-*"))


def test_write_is_idempotent(tmp_path: Path, draft: CapsuleDraft) -> None:
    first = write_capsule(tmp_path, draft)
    second = write_capsule(tmp_path, draft)
    assert first.capsule_id == second.capsule_id
    assert len([p for p in tmp_path.iterdir() if not p.name.startswith(".")]) == 1


def test_tampered_artifact_is_refused(tmp_path: Path, draft: CapsuleDraft) -> None:
    capsule = write_capsule(tmp_path, draft)
    media = capsule.path / "media" / "frame.png"
    media.write_bytes(b"\x89PNG evil")
    with pytest.raises(CapsuleIntegrityError, match="checksum"):
        read_capsule(capsule.path)


def test_edited_manifest_is_refused(tmp_path: Path, draft: CapsuleDraft) -> None:
    capsule = write_capsule(tmp_path, draft)
    manifest_path = capsule.path / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["outcome"]["success"] = True
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(CapsuleIntegrityError, match="does not match"):
        read_capsule(capsule.path)


def test_path_traversal_is_refused(tmp_path: Path, draft: CapsuleDraft) -> None:
    capsule = write_capsule(tmp_path, draft)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    data = json.loads((capsule.path / "manifest.json").read_text())
    data["artifacts"][0]["path"] = "../outside.bin"
    evil = tmp_path / "evil"
    evil.mkdir()
    (evil / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(CapsuleIntegrityError, match="escapes"):
        read_capsule(evil)


def test_symlinked_artifact_is_refused(tmp_path: Path, draft: CapsuleDraft) -> None:
    capsule = write_capsule(tmp_path, draft)
    media = capsule.path / "media" / "frame.png"
    target = tmp_path / "elsewhere.png"
    target.write_bytes(media.read_bytes())
    media.unlink()
    media.symlink_to(target)
    with pytest.raises(CapsuleIntegrityError, match="symlink"):
        read_capsule(capsule.path)


def test_pickled_arrays_are_refused(tmp_path: Path, draft: CapsuleDraft) -> None:
    capsule = write_capsule(tmp_path, draft)
    # Replace an array group with a pickle-bearing npz and re-sign the manifest, simulating a
    # malicious but internally consistent capsule.
    buffer = io.BytesIO()
    np.savez(buffer, payload=np.array([object()], dtype=object))
    target = capsule.path / "arrays" / "stochastic.npz"
    target.write_bytes(buffer.getvalue())
    with pytest.raises(CapsuleIntegrityError):
        read_capsule(capsule.path)  # checksum catches the swap
    loaded = read_capsule(capsule.path, verify=False)
    with pytest.raises(CapsuleIntegrityError, match="pickle"):
        loaded.arrays("stochastic")


def test_object_arrays_cannot_be_written(tmp_path: Path, manifest: CapsuleManifest) -> None:
    bad = CapsuleDraft(manifest=manifest, arrays={"g": {"x": np.array([object()], dtype=object)}})
    with pytest.raises(TypeError, match="object dtype"):
        write_capsule(tmp_path, bad)


@pytest.mark.parametrize("name", ["../x", "a/b", ".hidden", ""])
def test_invalid_member_names_are_rejected(
    tmp_path: Path, manifest: CapsuleManifest, name: str
) -> None:
    with pytest.raises(ValueError, match="invalid"):
        write_capsule(tmp_path, CapsuleDraft(manifest=manifest, media={name: b"x"}))


def test_npz_bytes_are_deterministic(tmp_path: Path, draft: CapsuleDraft) -> None:
    a = write_capsule(tmp_path / "a", draft)
    b = write_capsule(tmp_path / "b", draft)
    assert a.capsule_id == b.capsule_id
    for ref in a.manifest.artifacts:
        assert (a.path / ref.path).read_bytes() == (b.path / ref.path).read_bytes()
    with zipfile.ZipFile(a.path / "arrays" / "stochastic.npz") as archive:
        assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}


def test_npz_keeps_shapes_including_scalars(tmp_path: Path) -> None:
    arrays = {"scalar": np.array(3), "text": np.array("hi"), "row": np.zeros(2)}
    write_npz(tmp_path / "a.npz", arrays)
    loaded = read_npz(tmp_path / "a.npz")
    assert {k: v.shape for k, v in loaded.items()} == {"scalar": (), "text": (), "row": (2,)}
