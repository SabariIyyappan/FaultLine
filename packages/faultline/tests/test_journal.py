from __future__ import annotations

from pathlib import Path

import pytest

from faultline.journal import Journal, JournalMismatchError


def test_a_line_cut_short_by_a_crash_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    Journal(path, {"seed": 0}, resume=False).record("a", 1)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "b", "va')
    journal = Journal(path, {"seed": 0}, resume=True)
    assert "a" in journal
    assert "b" not in journal
    journal.record("b", 2)
    assert Journal(path, {"seed": 0}, resume=True)["b"] == 2
    assert len(Journal(path, {"seed": 0}, resume=False)) == 0


def test_resuming_with_other_settings_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    Journal(path, {"seed": 0, "attempts": 1}, resume=False).record("a", 1)
    with pytest.raises(JournalMismatchError, match="attempts"):
        Journal(path, {"seed": 0, "attempts": 2}, resume=True)
