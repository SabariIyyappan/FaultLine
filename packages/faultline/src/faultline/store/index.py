"""The local capsule store: capsule directories plus a SQLite index (plan section 13).

Capsule evidence is immutable and lives on disk. Mutable facts about capsules (lifecycle state,
aliases, links, reproduction attempts) live in SQLite and reference capsules by ID.

Keep the database on a local filesystem. Do not place it on network or sync drives such as
Google Drive; copy committed capsule directories there instead.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import TypeVar

from pydantic import JsonValue

from faultline.ids import content_id, is_capsule_id, stored_id, validate_alias
from faultline.schema import (
    Baseline,
    Calibration,
    ConformanceReport,
    GateReport,
    InvalidTransitionError,
    LifecycleState,
    MinimizationReport,
    ReproductionResult,
    ValidationReport,
    VerificationReport,
    can_transition,
)
from faultline.store.capsule import CapsuleDraft, LoadedCapsule, read_capsule, write_capsule
from faultline.store.errors import AmbiguousCapsuleRefError, CapsuleNotFoundError
from faultline.store.migrations import MIGRATIONS

DB_NAME = "faultline.sqlite"
CAPSULES_DIR = "capsules"
CALIBRATIONS_DIR = "calibrations"
CONFORMANCE_DIR = "conformance"

BASELINES_DIR = "baselines"
VALIDATIONS_DIR = "validations"
MINIMIZATIONS_DIR = "minimizations"
VERIFICATIONS_DIR = "verifications"
GATES_DIR = "gates"

_StackRecord = (
    Calibration
    | ConformanceReport
    | Baseline
    | ValidationReport
    | MinimizationReport
    | VerificationReport
    | GateReport
)
_R = TypeVar(
    "_R",
    Calibration,
    ConformanceReport,
    Baseline,
    ValidationReport,
    MinimizationReport,
    VerificationReport,
    GateReport,
)
MIN_PREFIX = 6


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class Transition:
    from_state: LifecycleState | None
    to_state: LifecycleState
    at: str
    actor: str
    evidence: dict[str, JsonValue]


@dataclass(frozen=True)
class CapsuleSummary:
    capsule_id: str
    state: LifecycleState
    task: str
    policy_name: str
    success: bool
    failure_mode: str | None
    captured_at: str


class CapsuleStore:
    """Local-first store of capsules. Safe to reopen; all writes are transactional."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.capsules_dir = root / CAPSULES_DIR
        self.capsules_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(root / DB_NAME, isolation_level=None, timeout=30.0)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> CapsuleStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def schema_version(self) -> int:
        row = self._db.execute("PRAGMA user_version").fetchone()
        return int(row[0])

    def _migrate(self) -> None:
        current = self.schema_version
        if current > len(MIGRATIONS):
            raise RuntimeError(
                f"store schema v{current} is newer than this FaultLine (v{len(MIGRATIONS)})"
            )
        for version in range(current, len(MIGRATIONS)):
            with self._tx():
                for statement in _split(MIGRATIONS[version]):
                    self._db.execute(statement)
                self._db.execute(f"PRAGMA user_version={version + 1}")

    @contextmanager
    def _tx(self) -> Generator[None, None, None]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    # ------------------------------------------------------------------ capsules
    def add(self, draft: CapsuleDraft, *, actor: str = "faultline") -> LoadedCapsule:
        """Write a capsule and register it as a candidate. Idempotent."""
        capsule = write_capsule(self.capsules_dir, draft)
        self._register(capsule, actor=actor)
        return capsule

    def import_capsule(self, source: Path, *, actor: str = "faultline") -> LoadedCapsule:
        """Verify an external capsule directory and copy it into the store. Idempotent."""
        verified = read_capsule(source)
        destination = self.capsules_dir / verified.capsule_id
        if not destination.exists():
            staging = self.capsules_dir / f".import-{verified.capsule_id}"
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(source, staging, symlinks=True)
            staging.rename(destination)
        capsule = read_capsule(destination)
        self._register(capsule, actor=actor)
        return capsule

    def _register(self, capsule: LoadedCapsule, *, actor: str) -> None:
        m = capsule.manifest
        with self._tx():
            inserted = self._db.execute(
                """INSERT OR IGNORE INTO capsules (id, state, created_at, captured_at, eval_id,
                   episode_id, failure_source, policy_name, checkpoint, benchmark, task, success,
                   oracle, failure_mode, parent_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    capsule.capsule_id,
                    LifecycleState.CANDIDATE.value,
                    _now(),
                    m.captured_at,
                    m.source.eval_id,
                    m.source.episode_id,
                    m.source.failure_source,
                    m.policy.name,
                    m.policy.checkpoint,
                    m.env.benchmark,
                    m.env.task,
                    int(m.outcome.success),
                    m.outcome.oracle,
                    m.outcome.failure_mode,
                    m.parent_id if m.parent_id and self._exists(m.parent_id) else None,
                ),
            ).rowcount
            if inserted:
                self._insert_transition(
                    capsule.capsule_id, None, LifecycleState.CANDIDATE, actor, {"event": "captured"}
                )

    def _exists(self, capsule_id: str) -> bool:
        return (
            self._db.execute("SELECT 1 FROM capsules WHERE id = ?", (capsule_id,)).fetchone()
            is not None
        )

    def resolve(self, ref: str) -> str:
        """Resolve a full ID, an alias, or a unique ID prefix to a capsule ID."""
        if is_capsule_id(ref) and self._exists(ref):
            return ref
        row = self._db.execute("SELECT capsule_id FROM aliases WHERE alias = ?", (ref,)).fetchone()
        if row:
            return str(row["capsule_id"])
        if len(ref) >= MIN_PREFIX and all(c in "0123456789abcdef" for c in ref):
            rows = self._db.execute(
                "SELECT id FROM capsules WHERE id LIKE ? LIMIT 2", (ref + "%",)
            ).fetchall()
            if len(rows) == 1:
                return str(rows[0]["id"])
            if len(rows) > 1:
                raise AmbiguousCapsuleRefError(
                    f"{ref!r} fits more than one capsule; use more characters of the ID"
                )
        raise CapsuleNotFoundError(
            f"no capsule {ref!r} in {self.root}. `faultline list` shows what is there, and --store "
            f"chooses another folder. A shortened ID needs at least {MIN_PREFIX} characters"
        )

    def get(self, ref: str) -> LoadedCapsule:
        return read_capsule(self.capsules_dir / self.resolve(ref))

    def list(
        self, *, state: LifecycleState | None = None, limit: int = 100
    ) -> list[CapsuleSummary]:
        query = "SELECT * FROM capsules"
        params: tuple[str | int, ...] = ()
        if state is not None:
            query += " WHERE state = ?"
            params = (state.value,)
        query += " ORDER BY captured_at DESC, id LIMIT ?"
        rows = self._db.execute(query, (*params, limit)).fetchall()
        return [
            CapsuleSummary(
                capsule_id=row["id"],
                state=LifecycleState(row["state"]),
                task=row["task"],
                policy_name=row["policy_name"],
                success=bool(row["success"]),
                failure_mode=row["failure_mode"],
                captured_at=row["captured_at"],
            )
            for row in rows
        ]

    def ids(self, state: LifecycleState) -> tuple[str, ...]:
        """Every capsule in ``state``, oldest first."""
        rows = self._db.execute(
            "SELECT id FROM capsules WHERE state = ? ORDER BY captured_at, id", (state.value,)
        ).fetchall()
        return tuple(str(row["id"]) for row in rows)

    # ------------------------------------------------------------------ aliases
    def aliases(self, ref: str) -> list[str]:
        rows = self._db.execute(
            "SELECT alias FROM aliases WHERE capsule_id = ? ORDER BY alias", (self.resolve(ref),)
        ).fetchall()
        return [str(row["alias"]) for row in rows]

    def children(self, ref: str) -> list[str]:
        """Capsules recorded under a smaller condition of this one."""
        rows = self._db.execute(
            "SELECT id FROM capsules WHERE parent_id = ? ORDER BY created_at", (self.resolve(ref),)
        ).fetchall()
        return [str(row["id"]) for row in rows]

    def set_alias(self, ref: str, alias: str) -> None:
        capsule_id = self.resolve(ref)
        validate_alias(alias)
        with self._tx():
            self._db.execute(
                "INSERT INTO aliases (alias, capsule_id) VALUES (?, ?) "
                "ON CONFLICT(alias) DO UPDATE SET capsule_id = excluded.capsule_id",
                (alias, capsule_id),
            )

    # ------------------------------------------------------------------ lifecycle
    def state(self, ref: str) -> LifecycleState:
        row = self._db.execute(
            "SELECT state FROM capsules WHERE id = ?", (self.resolve(ref),)
        ).fetchone()
        return LifecycleState(row["state"])

    def transition(
        self,
        ref: str,
        target: LifecycleState,
        *,
        actor: str,
        evidence: dict[str, JsonValue],
    ) -> None:
        """Move a capsule to ``target``, recording who did it and why."""
        capsule_id = self.resolve(ref)
        with self._tx():
            row = self._db.execute(
                "SELECT state FROM capsules WHERE id = ?", (capsule_id,)
            ).fetchone()
            current = LifecycleState(row["state"])
            if not can_transition(current, target):
                raise InvalidTransitionError(current, target)
            self._db.execute(
                "UPDATE capsules SET state = ? WHERE id = ?", (target.value, capsule_id)
            )
            self._insert_transition(capsule_id, current, target, actor, evidence)

    def _insert_transition(
        self,
        capsule_id: str,
        current: LifecycleState | None,
        target: LifecycleState,
        actor: str,
        evidence: dict[str, JsonValue],
    ) -> None:
        self._db.execute(
            "INSERT INTO transitions (capsule_id, from_state, to_state, at, actor, evidence) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                capsule_id,
                current.value if current else None,
                target.value,
                _now(),
                actor,
                json.dumps(evidence, sort_keys=True),
            ),
        )

    def history(self, ref: str) -> list[Transition]:
        rows = self._db.execute(
            "SELECT * FROM transitions WHERE capsule_id = ? ORDER BY id", (self.resolve(ref),)
        ).fetchall()
        return [
            Transition(
                from_state=LifecycleState(row["from_state"]) if row["from_state"] else None,
                to_state=LifecycleState(row["to_state"]),
                at=row["at"],
                actor=row["actor"],
                evidence=json.loads(row["evidence"]),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------ links and attempts
    def link(self, src_ref: str, dst: str, kind: str) -> None:
        """Link a capsule to another capsule, checkpoint, dataset, or run (by opaque ID)."""
        with self._tx():
            self._db.execute(
                "INSERT OR IGNORE INTO links (src, dst, kind, created_at) VALUES (?, ?, ?, ?)",
                (self.resolve(src_ref), dst, kind, _now()),
            )

    def links(self, ref: str, kind: str | None = None) -> list[tuple[str, str]]:
        query = "SELECT dst, kind FROM links WHERE src = ?"
        params: tuple[str, ...] = (self.resolve(ref),)
        if kind is not None:
            query += " AND kind = ?"
            params = (*params, kind)
        return [
            (row["dst"], row["kind"])
            for row in self._db.execute(query + " ORDER BY created_at", params)
        ]

    def record_attempt(self, result: ReproductionResult) -> int:
        capsule_id = self.resolve(result.capsule_id)
        with self._tx():
            cursor = self._db.execute(
                "INSERT INTO attempts (capsule_id, kind, level, result, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    capsule_id,
                    result.kind.value,
                    result.level.value,
                    result.model_dump_json(),
                    _now(),
                ),
            )
        return int(cursor.lastrowid or 0)

    def attempts(self, ref: str) -> list[ReproductionResult]:
        rows = self._db.execute(
            "SELECT result FROM attempts WHERE capsule_id = ? ORDER BY id", (self.resolve(ref),)
        ).fetchall()
        return [ReproductionResult.model_validate_json(row["result"]) for row in rows]

    # ------------------------------------------------------------------ stack evidence
    def save_calibration(self, calibration: Calibration) -> str:
        """Store a calibration as a content-addressed JSON file and return its ID."""
        return self._save_record(CALIBRATIONS_DIR, calibration)

    def get_calibration(self, ref: str) -> Calibration:
        return self._get_record(CALIBRATIONS_DIR, ref, Calibration)

    def latest_calibration(self, stack: str) -> tuple[str, Calibration] | None:
        return self._latest_record(CALIBRATIONS_DIR, stack, Calibration)

    def save_conformance(self, report: ConformanceReport) -> str:
        """Store an adapter conformance report and return its ID."""
        return self._save_record(CONFORMANCE_DIR, report)

    def get_conformance(self, ref: str) -> ConformanceReport:
        return self._get_record(CONFORMANCE_DIR, ref, ConformanceReport)

    def latest_conformance(self, stack: str) -> tuple[str, ConformanceReport] | None:
        return self._latest_record(CONFORMANCE_DIR, stack, ConformanceReport)

    def save_baseline(self, baseline: Baseline) -> str:
        """Store a clean failure rate and return its ID."""
        return self._save_record(BASELINES_DIR, baseline)

    def get_baseline(self, ref: str) -> Baseline:
        return self._get_record(BASELINES_DIR, ref, Baseline)

    def latest_baseline(self, stack: str) -> tuple[str, Baseline] | None:
        return self._latest_record(BASELINES_DIR, stack, Baseline)

    def save_validation(self, report: ValidationReport) -> str:
        """Store a validation report and return its ID."""
        return self._save_record(VALIDATIONS_DIR, report)

    def get_validation(self, ref: str) -> ValidationReport:
        return self._get_record(VALIDATIONS_DIR, ref, ValidationReport)

    def save_minimization(self, report: MinimizationReport) -> str:
        """Store a minimization report and return its ID."""
        return self._save_record(MINIMIZATIONS_DIR, report)

    def get_minimization(self, ref: str) -> MinimizationReport:
        return self._get_record(MINIMIZATIONS_DIR, ref, MinimizationReport)

    def save_verification(self, report: VerificationReport) -> str:
        """Store a verification report and return its ID."""
        return self._save_record(VERIFICATIONS_DIR, report)

    def get_verification(self, ref: str) -> VerificationReport:
        return self._get_record(VERIFICATIONS_DIR, ref, VerificationReport)

    def save_gate(self, report: GateReport) -> str:
        """Store a gate report and return its ID."""
        return self._save_record(GATES_DIR, report)

    def get_gate(self, ref: str) -> GateReport:
        return self._get_record(GATES_DIR, ref, GateReport)

    def _save_record(self, kind: str, record: _StackRecord) -> str:
        ref = content_id(record)
        directory = self.root / kind
        directory.mkdir(exist_ok=True)
        path = directory / f"{ref}.json"
        if not path.exists():
            staging = directory / f".{ref}.partial"
            staging.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
            staging.replace(path)
        return ref

    def _get_record(self, kind: str, ref: str, model: type[_R]) -> _R:
        directory = self.root / kind
        matches = sorted(directory.glob(f"{ref}*.json")) if len(ref) >= MIN_PREFIX else []
        if len(matches) != 1:
            raise CapsuleNotFoundError(f"no single {kind} record fits {ref!r}")
        text = matches[0].read_text(encoding="utf-8")
        if stored_id(text) != matches[0].stem:
            raise ValueError(f"{kind} record {matches[0].stem} does not match its content")
        return model.model_validate_json(text)

    def _latest_record(self, kind: str, stack: str, model: type[_R]) -> tuple[str, _R] | None:
        directory = self.root / kind
        found: list[tuple[str, str, _R]] = []
        paths: list[Path] = sorted(directory.glob("*.json")) if directory.exists() else []
        for path in paths:
            record = model.model_validate_json(path.read_text(encoding="utf-8"))
            if record.stack == stack:
                found.append((record.created_at, path.stem, record))
        if not found:
            return None
        _, ref, record = max(found, key=lambda item: (item[0], item[1]))
        return ref, record


def _split(script: str) -> list[str]:
    return [statement.strip() for statement in script.split(";") if statement.strip()]
