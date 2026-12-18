"""Versioned SQLite migrations for the capsule index.

Each entry upgrades the database by one version. Entries are append-only: never edit a released
migration, add a new one.
"""

from __future__ import annotations

MIGRATIONS: tuple[str, ...] = (
    # 1: initial schema
    """
    CREATE TABLE capsules (
        id            TEXT PRIMARY KEY,
        state         TEXT NOT NULL,
        created_at    TEXT NOT NULL,
        captured_at   TEXT NOT NULL,
        eval_id       TEXT NOT NULL,
        episode_id    TEXT NOT NULL,
        failure_source TEXT NOT NULL,
        policy_name   TEXT NOT NULL,
        checkpoint    TEXT NOT NULL,
        benchmark     TEXT NOT NULL,
        task          TEXT NOT NULL,
        success       INTEGER NOT NULL,
        oracle        TEXT,
        failure_mode  TEXT,
        parent_id     TEXT REFERENCES capsules(id)
    );
    CREATE INDEX capsules_state ON capsules(state);
    CREATE INDEX capsules_task ON capsules(benchmark, task);

    CREATE TABLE aliases (
        alias       TEXT PRIMARY KEY,
        capsule_id  TEXT NOT NULL REFERENCES capsules(id)
    );

    CREATE TABLE transitions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        capsule_id  TEXT NOT NULL REFERENCES capsules(id),
        from_state  TEXT,
        to_state    TEXT NOT NULL,
        at          TEXT NOT NULL,
        actor       TEXT NOT NULL,
        evidence    TEXT NOT NULL
    );
    CREATE INDEX transitions_capsule ON transitions(capsule_id);

    CREATE TABLE links (
        src         TEXT NOT NULL REFERENCES capsules(id),
        dst         TEXT NOT NULL,
        kind        TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        PRIMARY KEY (src, dst, kind)
    );

    CREATE TABLE attempts (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        capsule_id  TEXT NOT NULL REFERENCES capsules(id),
        kind        TEXT NOT NULL,
        level       TEXT NOT NULL,
        result      TEXT NOT NULL,
        created_at  TEXT NOT NULL
    );
    CREATE INDEX attempts_capsule ON attempts(capsule_id);
    """,
)
