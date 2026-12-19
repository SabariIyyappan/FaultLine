"""Append-only progress journal, so an interrupted experiment can resume.

The first line describes the run. Each later line records one finished unit of work under a unique
key. A line cut short by a crash is dropped, and that unit runs again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import JsonValue


class JournalMismatchError(RuntimeError):
    """The journal on disk belongs to a run with different settings."""


class Journal:
    def __init__(self, path: Path, header: dict[str, JsonValue], *, resume: bool) -> None:
        self.path = path
        self._done: dict[str, JsonValue] = {}
        lines: list[str] = []
        if resume and path.exists():
            text = path.read_text(encoding="utf-8")
            lines = text[: text.rfind("\n") + 1].splitlines()
        if lines:
            found = json.loads(lines[0])
            if found != header:
                changed = sorted(
                    k for k in {*found, *header} if found.get(k, None) != header.get(k)
                )
                raise JournalMismatchError(
                    f"cannot resume {path}: {', '.join(changed)} changed since it was started"
                )
            for line in lines[1:]:
                entry = json.loads(line)
                self._done[entry["key"]] = entry["value"]
        else:
            lines = [json.dumps(header, sort_keys=True)]
        # Rewrite through a temporary file, which also removes a line cut short by a crash.
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.name}.partial")
        staging.write_text("\n".join(lines) + "\n", encoding="utf-8")
        staging.replace(path)

    def __len__(self) -> int:
        return len(self._done)

    def __contains__(self, key: str) -> bool:
        return key in self._done

    def __getitem__(self, key: str) -> JsonValue:
        return self._done[key]

    def record(self, key: str, value: JsonValue) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "value": value}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._done[key] = value
