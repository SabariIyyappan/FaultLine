"""Create a starter adapter package that runs as generated (plan section 10)."""

from __future__ import annotations

import re
from pathlib import Path

_NAME = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
_SUFFIX = ".tmpl"
_TEMPLATE = Path(__file__).parent / "templates" / "adapter"


def create_adapter(name: str, parent: Path) -> Path:
    """Write an installable package for the stack ``name`` into ``parent`` and return its folder."""
    if not _NAME.match(name):
        raise ValueError(
            f"invalid stack name {name!r}: use lowercase letters, digits, and single dashes, "
            "such as my-robot"
        )
    dist = f"faultline-{name}"
    values = {
        "name": name,
        "dist": dist,
        "package": dist.replace("-", "_"),
        "class": "".join(part.capitalize() for part in name.split("-")),
    }
    target = parent / dist
    if target.exists():
        raise FileExistsError(f"{target} already exists; nothing was changed")
    for source in sorted(_TEMPLATE.rglob(f"*{_SUFFIX}")):
        relative = source.relative_to(_TEMPLATE).as_posix().removesuffix(_SUFFIX)
        text = source.read_text(encoding="utf-8")
        for key, value in values.items():
            text = text.replace("{{" + key + "}}", value)
        path = target / relative.replace("__package__", values["package"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return target
