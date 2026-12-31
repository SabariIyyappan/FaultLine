"""Checks that keep the documentation complete and in step with the code."""

from __future__ import annotations

import re
from pathlib import Path

import typer

from faultline import __version__
from faultline.cli import app

ROOT = Path(__file__).parents[3]
DOCS = ROOT / "website/src/content/docs/docs"
PAGES = {str(p.relative_to(DOCS)): p.read_text(encoding="utf-8") for p in DOCS.rglob("*.md")}
DEVELOPMENT = ("version", "schema ", "bench ", "experiment ")
"""Commands for FaultLine's own development. The reference is enough for them."""


def _names(group: typer.Typer, prefix: str = "") -> list[str]:
    names = [
        prefix + (c.name or getattr(c.callback, "__name__", "").replace("_", "-"))
        for c in group.registered_commands
    ]
    for sub in group.registered_groups:
        assert sub.typer_instance is not None
        names += _names(sub.typer_instance, f"{prefix}{sub.name} ")
    return names


def test_every_command_is_explained_outside_the_reference() -> None:
    explained = "\n".join(text for name, text in PAGES.items() if not name.startswith("reference/"))
    missing = [
        name
        for name in _names(app)
        if not name.startswith(DEVELOPMENT) and not re.search(rf"faultline {name}\b", explained)
    ]
    assert not missing, f"no guide shows how to use: {missing}"


def test_every_command_is_in_the_reference() -> None:
    listed = re.findall(
        r"^### `faultline (.+)`$", PAGES["reference/commands.md"], flags=re.MULTILINE
    )
    assert sorted(listed) == sorted(_names(app))


def test_pages_name_the_current_version() -> None:
    for name, text in PAGES.items():
        versions = set(re.findall(r"(?:FaultLine|faultline-mujoco)@v?(\d+\.\d+\.\d+)", text))
        assert versions <= {__version__}, f"{name} names version {versions}, not {__version__}"


def test_action_page_lists_every_input() -> None:
    action = (ROOT / "action.yml").read_text(encoding="utf-8")
    inputs = re.findall(r"^  ([\w-]+):$", action.split("outputs:")[0], flags=re.MULTILINE)
    assert inputs
    for name in inputs:
        assert f"| `{name}` |" in PAGES["reference/github-action.md"], name
