from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from faultline.adapters import ArtifactStore
from faultline.schema import (
    AttemptKind,
    CapsuleManifest,
    InvalidTransitionError,
    LifecycleState,
    ReproductionLevel,
    ReproductionResult,
)
from faultline.store.artifacts import LocalArtifactStore
from faultline.store.capsule import CapsuleDraft, write_capsule
from faultline.store.errors import AmbiguousCapsuleRefError, CapsuleNotFoundError
from faultline.store.index import CapsuleStore

S = LifecycleState


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CapsuleStore]:
    with CapsuleStore(tmp_path / "store") as opened:
        yield opened


def _draft(manifest: CapsuleManifest, episode: str = "ep-3") -> CapsuleDraft:
    source = manifest.source.model_copy(update={"episode_id": episode})
    return CapsuleDraft(manifest=manifest.model_copy(update={"source": source}))


def test_add_registers_candidate_once(store: CapsuleStore, manifest: CapsuleManifest) -> None:
    first = store.add(_draft(manifest))
    second = store.add(_draft(manifest))
    assert first.capsule_id == second.capsule_id
    assert store.state(first.capsule_id) is S.CANDIDATE
    assert [t.to_state for t in store.history(first.capsule_id)] == [S.CANDIDATE]
    assert len(store.list()) == 1


def test_resolve_by_prefix_and_alias(store: CapsuleStore, manifest: CapsuleManifest) -> None:
    capsule = store.add(_draft(manifest))
    assert store.resolve(capsule.capsule_id[:8]) == capsule.capsule_id
    store.set_alias(capsule.capsule_id, "toy-push-camera-001")
    assert store.get("toy-push-camera-001").capsule_id == capsule.capsule_id
    with pytest.raises(CapsuleNotFoundError):
        store.resolve("does-not-exist")
    with pytest.raises(CapsuleNotFoundError):
        store.resolve(capsule.capsule_id[:3])


def test_ambiguous_prefix(
    store: CapsuleStore, manifest: CapsuleManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [store.add(_draft(manifest, f"ep-{i}")).capsule_id for i in range(40)]
    first_chars = [capsule_id[0] for capsule_id in ids]
    shared = next(c for c in first_chars if first_chars.count(c) > 1)
    # Prefixes shorter than the minimum are never accepted.
    with pytest.raises(CapsuleNotFoundError):
        store.resolve(shared)
    monkeypatch.setattr("faultline.store.index.MIN_PREFIX", 1)
    with pytest.raises(AmbiguousCapsuleRefError):
        store.resolve(shared)


def test_lifecycle_transitions_are_validated_and_recorded(
    store: CapsuleStore, manifest: CapsuleManifest
) -> None:
    capsule_id = store.add(_draft(manifest)).capsule_id
    store.transition(capsule_id, S.VALIDATED, actor="validator", evidence={"failures": 9, "n": 10})
    store.transition(capsule_id, S.CONFIRMED, actor="validator", evidence={})
    with pytest.raises(InvalidTransitionError):
        store.transition(capsule_id, S.VERIFIED, actor="x", evidence={})
    history = store.history(capsule_id)
    assert [t.to_state for t in history] == [S.CANDIDATE, S.VALIDATED, S.CONFIRMED]
    assert history[1].evidence == {"failures": 9, "n": 10}
    assert history[1].actor == "validator"
    assert [c.capsule_id for c in store.list(state=S.CONFIRMED)] == [capsule_id]


def test_attempts_and_links(store: CapsuleStore, manifest: CapsuleManifest) -> None:
    capsule_id = store.add(_draft(manifest)).capsule_id
    result = ReproductionResult(
        capsule_id=capsule_id,
        kind=AttemptKind.ACTION_REPLAY,
        level=ReproductionLevel.EXACT_EXECUTION_REPLAY,
        attempts=1,
        outcome_reproductions=1,
        failure_mode_reproductions=1,
    )
    store.record_attempt(result)
    assert store.attempts(capsule_id) == [result]
    store.link(capsule_id, "hf://org/repaired-ckpt", "repaired_by")
    store.link(capsule_id, "hf://org/repaired-ckpt", "repaired_by")
    assert store.links(capsule_id) == [("hf://org/repaired-ckpt", "repaired_by")]


def test_store_survives_reopen(tmp_path: Path, manifest: CapsuleManifest) -> None:
    root = tmp_path / "store"
    with CapsuleStore(root) as first:
        capsule_id = first.add(_draft(manifest)).capsule_id
        first.transition(capsule_id, S.REJECTED, actor="v", evidence={})
    with CapsuleStore(root) as second:
        assert second.schema_version == 1
        assert second.state(capsule_id) is S.REJECTED


def test_import_external_capsule(
    tmp_path: Path, store: CapsuleStore, manifest: CapsuleManifest
) -> None:
    external = write_capsule(tmp_path / "downloads", _draft(manifest, "shared"))
    imported = store.import_capsule(external.path)
    assert imported.capsule_id == external.capsule_id
    assert store.import_capsule(external.path).capsule_id == imported.capsule_id
    assert store.state(imported.capsule_id) is S.CANDIDATE


def test_local_artifact_store(tmp_path: Path) -> None:
    artifacts: ArtifactStore = LocalArtifactStore(tmp_path / "artifacts")  # structural check
    source = tmp_path / "video.mp4"
    source.write_bytes(b"mp4")
    uri = artifacts.put(source, "runs/r1/video.mp4")
    assert uri.startswith("file://")
    assert artifacts.exists("runs/r1/video.mp4")
    out = artifacts.get("runs/r1/video.mp4", tmp_path / "out.mp4")
    assert out.read_bytes() == b"mp4"
    with pytest.raises(ValueError, match="invalid"):
        artifacts.put(source, "../escape")
