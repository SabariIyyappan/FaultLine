"""Write the reference pages of the documentation from the code.

python scripts/docs_reference.py            # write the pages
python scripts/docs_reference.py --check    # fail if a page is out of date
"""

from __future__ import annotations

import ast
import inspect
import os
import re
import sys
from pathlib import Path
from typing import Any, get_args, get_type_hints

os.environ.pop("FAULTLINE_STORE", None)  # it would show up as a default

import typer.main

from faultline import schema
from faultline.cli import app

ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "packages/faultline/src/faultline"
PAGES = ROOT / "website/src/content/docs/docs/reference"
NOTE = "<!-- Written by scripts/docs_reference.py. Change the code, then run it again. -->\n"

GROUPS: list[tuple[str, str, list[str]]] = [
    (
        "Capture and look",
        "Run your stack, save its failures, and see what was saved. "
        "Guide: [Quickstart](../../quickstart/).",
        ["stacks", "capture", "list", "show"],
    ),
    (
        "Replay and diagnose",
        "Bring a failure back, and find where it differs. "
        "Guide: [Replay a failure](../../guides/replay-and-diagnose/).",
        ["replay", "rerun", "calibrate", "diff"],
    ),
    (
        "Confirm and find the cause",
        "Decide whether a failure is more than chance, and what it needs. "
        "Guide: [Confirm a failure](../../guides/confirm-and-find-the-cause/).",
        ["baseline", "validate", "minimize", "promote", "retire"],
    ),
    (
        "Prepare training data",
        "Turn a named failure into training data. "
        "Guide: [Prepare training data](../../guides/prepare-training-data/).",
        ["repair plan", "repair prepare", "repair train"],
    ),
    (
        "Compare and guard",
        "See whether a new checkpoint is better, and keep old failures out. Guides: "
        "[Compare two policies](../../guides/compare-policies/) and "
        "[Block old failures in CI](../../guides/gate-in-ci/).",
        ["verify", "accept", "gate"],
    ),
    (
        "Connect a stack",
        "Create and check the adapters for your own policy and simulator. "
        "Guide: [Connect your stack](../../guides/connect-your-stack/).",
        ["adapter new", "adapter check"],
    ),
    (
        "For FaultLine's own development",
        "You will rarely need these. They measure FaultLine itself and publish its file formats.",
        [
            "version",
            "schema export",
            "bench capture",
            "experiment reproduction",
            "experiment drift-capture",
            "experiment drift",
            "experiment drift-bugs",
        ],
    ),
]


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


# ---------------------------------------------------------------------------- commands
def commands(group: Any, functions: typer.Typer, prefix: str = "") -> dict[str, Any]:
    """Each command by its full name, with the type of each of its values."""
    found: dict[str, Any] = {}
    for info in functions.registered_commands:
        assert info.callback is not None
        name = info.name or info.callback.__name__.replace("_", "-")
        found[prefix + name] = (group.commands[name], get_type_hints(info.callback))
    for info in functions.registered_groups:
        assert info.name is not None
        assert info.typer_instance is not None
        found |= commands(group.commands[info.name], info.typer_instance, f"{prefix}{info.name} ")
    return found


def default_of(parameter: Any) -> str:
    value = parameter.default
    if parameter.required:
        return "required"
    if value is None or value == [] or value == ():
        return ""
    if isinstance(value, bool):
        if parameter.secondary_opts:
            return f"`{(parameter.opts if value else parameter.secondary_opts)[-1]}`"
        return "on" if value else "off"
    return f"`{value}`"


def value_name(hint: Any) -> str:
    """What to type after an option. Nothing for a switch."""
    kinds = {bool: "", int: "NUMBER", float: "NUMBER", Path: "PATH", str: "TEXT"}
    while hint not in kinds:
        hint = next(a for a in get_args(hint) if a is not type(None))  # Optional, list
    return kinds[hint]


def command_entry(name: str, command: Any, hints: dict[str, Any]) -> str:
    arguments = [p for p in command.params if p.param_type_name == "argument"]
    options = [p for p in command.params if p.param_type_name == "option" and p.name != "help"]
    if missing := [p.name for p in [*arguments, *options] if not p.help]:
        raise SystemExit(f"faultline {name}: no help text for {', '.join(missing)}")
    usage = [f"faultline {name}"]
    for p in arguments:
        shown = p.name.replace("_", "-")
        usage.append(f"<{shown.removesuffix('s')}>..." if p.nargs == -1 else f"<{shown}>")
    usage += [f"{p.opts[0]} {value_name(hints[p.name])}" for p in options if p.required]
    if any(not p.required for p in options):
        usage.append("[options]")
    text = plain(command.help)
    lines = [f"### `faultline {name}`", "", text, "", "```bash", " ".join(usage), "```", ""]
    if arguments:
        lines += ["| Argument | Meaning |", "| --- | --- |"]
        lines += [f"| `{p.name.replace('_', '-')}` | {cell(p.help)} |" for p in arguments]
        lines.append("")
    if options:
        lines += ["| Option | Meaning | Default |", "| --- | --- | --- |"]
        for p in options:
            flags = ", ".join(f"`{o}`" for o in [*p.opts, *p.secondary_opts])
            kind = value_name(hints[p.name])
            lines.append(
                f"| {flags}{f' {kind}' if kind else ''} | {cell(p.help)} | {default_of(p)} |"
            )
        lines.append("")
    return "\n".join(lines)


def commands_page() -> str:
    found = commands(typer.main.get_command(app), app)
    listed = [name for _, _, names in GROUPS for name in names]
    if sorted(listed) != sorted(found):
        raise SystemExit(f"GROUPS does not match the CLI: {sorted(set(listed) ^ set(found))}")
    lines = [
        "---",
        "title: Commands",
        "description: Every FaultLine command, with all of its options.",
        "---",
        "",
        NOTE,
        "Every command, with all of its options. `faultline <command> --help` shows the same in "
        "your terminal.",
        "",
        "- **`<capsule>` or `<ref>`** is a capsule ID, the first characters of one (at least six), "
        "or the name you gave it with `promote`.",
        "- **`--store`** is the folder that holds your capsules. Set `FAULTLINE_STORE` once instead "
        "of repeating it.",
        "- **Exit codes** are explained in [Settings and exit codes](../settings/).",
        "",
    ]
    for title, text, names in GROUPS:
        lines += [f"## {title}", "", text, ""]
        lines += [command_entry(name, *found[name]) for name in names]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------- Python API
def plain(text: str | None) -> str:
    """A docstring as Markdown: no reStructuredText roles, and no references to our records."""
    text = inspect.cleandoc(text or "")
    text = re.sub(r"\s*\((?:plan section [\d.]+|ADR \d{4})(?:, ADR \d{4})?\)", "", text)
    text = re.sub(r":\w+:`~?(?:[a-z_]\w*\.)*([^`]+)`", r"`\1`", text)
    return re.sub(r"``([^`]+)``", r"`\1`", text)


def class_node(file: str, name: str) -> ast.ClassDef:
    tree = ast.parse((SOURCE / file).read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def signature(node: ast.FunctionDef, name: str) -> str:
    def entry(argument: ast.arg, value: ast.expr | None) -> str:
        kind = f": {ast.unparse(argument.annotation)}" if argument.annotation else ""
        return f"{argument.arg}{kind}{f' = {ast.unparse(value)}' if value is not None else ''}"

    a = node.args
    defaults = [None] * (len(a.args) - len(a.defaults)) + list(a.defaults)
    parts = [entry(*pair) for pair in zip(a.args, defaults, strict=True)]
    if a.args and a.args[0].arg in ("self", "cls"):
        parts = parts[1:]
    if a.kwonlyargs:
        parts += ["*", *(entry(*pair) for pair in zip(a.kwonlyargs, a.kw_defaults, strict=True))]
    returns = "" if node.returns is None or node.name == "__init__" else ast.unparse(node.returns)
    end = f") -> {returns}" if returns else ")"
    line = f"{name}({', '.join(parts)}{end}"
    if len(line) <= 88:
        return line
    return f"{name}(\n{''.join(f'    {part},{chr(10)}' for part in parts)}{end}"


def class_entry(file: str, name: str, module: str, methods: list[str] | None = None) -> str:
    """One class: its description, its fields, and its methods."""
    node = class_node(file, name)
    lines = [f"### `{name}`", "", f"`from {module} import {name}`", ""]
    text = plain(ast.get_docstring(node, clean=False))
    if text:
        lines += [text, ""]
    fields: list[tuple[str, str, str]] = []
    for item, after in zip(node.body, [*node.body[1:], None], strict=True):
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            doc = ""
            if isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant):
                doc = plain(str(after.value.value))
            fields.append((item.target.id, ast.unparse(item.annotation), doc))
    if fields:
        lines += ["| Field | Type | Meaning |", "| --- | --- | --- |"]
        lines += [f"| `{f}` | `{cell(kind)}` | {cell(doc)} |" for f, kind, doc in fields]
        lines.append("")
    for item in node.body:
        if not isinstance(item, ast.FunctionDef):
            continue
        shown = item.name
        if item.name == "__init__":
            shown = name
        elif item.name.startswith("_") or (methods is not None and item.name not in methods):
            continue
        elif any(isinstance(d, ast.Name) and d.id == "classmethod" for d in item.decorator_list):
            shown = f"{name}.{item.name}"
        lines += ["```python", signature(item, shown), "```", ""]
        text = plain(ast.get_docstring(item, clean=False))
        if text:
            lines += [text, ""]
    return "\n".join(lines)


def contract_entry(name: str) -> str:
    """One pydantic contract: its fields and their descriptions."""
    model: Any = getattr(schema, name)
    lines = [f"### `{name}`", "", f"`from faultline.schema import {name}`", ""]
    if model.__doc__:
        lines += [plain(model.__doc__), ""]
    lines += ["| Field | Meaning | Default |", "| --- | --- | --- |"]
    for field, info in model.model_fields.items():
        if info.is_required():
            default = "required"
        elif info.default_factory is not None:
            default = "empty"
        else:
            default = "" if info.default is None else f"`{info.default}`"
        lines.append(f"| `{field}` | {cell(info.description or '')} | {default} |")
    return "\n".join([*lines, ""])


def api_page() -> str:
    recorder = ["for_stack", "episode"]
    episode = ["inference", "step", "end", "discard"]
    sections: list[tuple[str, str, list[str]]] = [
        (
            "Record",
            "Save failures from a test loop you already have. "
            "Guide: [Record failures from your test loop](../../guides/record-failures/).",
            [
                class_entry("recorder.py", "Recorder", "faultline", recorder),
                class_entry(
                    "recorder.py", "EpisodeRecorder", "faultline.recorder", episode
                ).replace(
                    "```python\nEpisodeRecorder(recorder: Recorder, episode_id: str)\n```\n\n", ""
                ),
                class_entry("recorder.py", "RecorderStats", "faultline.recorder"),
            ],
        ),
        (
            "Connect",
            "What you write for your own policy and simulator. "
            "Guide: [Connect your stack](../../guides/connect-your-stack/).",
            [
                class_entry("stacks.py", "Stack", "faultline.stacks", []),
                class_entry("adapters/protocols.py", "PolicyAdapter", "faultline.adapters"),
                class_entry("adapters/protocols.py", "EnvAdapter", "faultline.adapters"),
                class_entry("placeholders.py", "RandomPolicy", "faultline.placeholders", []),
            ],
        ),
        (
            "Prepare training data",
            "Guide: [Prepare training data](../../guides/prepare-training-data/).",
            [
                class_entry("adapters/protocols.py", "Demonstrations", "faultline.adapters"),
                class_entry("adapters/types.py", "DemoCopy", "faultline.adapters"),
                class_entry("adapters/protocols.py", "RepairBackend", "faultline.adapters"),
            ],
        ),
        (
            "Name failures",
            "Oracles decide what counts as a failure and what to call it.",
            [
                class_entry("adapters/protocols.py", "FailureOracle", "faultline.adapters"),
                class_entry("adapters/types.py", "OracleVerdict", "faultline.adapters"),
                class_entry("oracles.py", "TaskOutcomeOracle", "faultline.oracles", []),
                class_entry("oracles.py", "NearMissOracle", "faultline.oracles", []),
                class_entry("oracles.py", "DroppedObjectOracle", "faultline.oracles", []),
            ],
        ),
        (
            "Data your adapters pass",
            "`Array` is a NumPy array. `Snapshot` is a dictionary of named arrays.",
            [
                class_entry("adapters/types.py", name, "faultline.adapters")
                for name in ("Observation", "InferenceOutput", "StepOutput")
            ],
        ),
        (
            "Descriptions of your stack",
            "Small records that say what your policy and simulator are and can do.",
            [
                contract_entry(name)
                for name in (
                    "PolicyIdentity",
                    "ActionChunkConfig",
                    "EnvIdentity",
                    "PolicyCapabilities",
                    "EnvCapabilities",
                    "ConstructionRecipe",
                    "ChannelSpec",
                    "PerturbationSpace",
                    "PerturbationAxis",
                )
            ],
        ),
    ]
    lines = [
        "---",
        "title: Python API",
        "description: The classes you use to record failures and connect your own stack.",
        "---",
        "",
        NOTE,
        "The classes you use to record failures and connect your own stack. FaultLine is an alpha: "
        "they may change before v1.0, and the "
        "[changelog](https://github.com/SabariIyyappan/FaultLine/blob/main/CHANGELOG.md) says how.",
        "",
    ]
    for title, text, entries in sections:
        lines += [f"## {title}", "", text, "", *entries]
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    pages = {"commands.md": commands_page(), "python-api.md": api_page()}
    if "--check" in sys.argv[1:]:
        stale = [
            name
            for name, text in pages.items()
            if not (PAGES / name).is_file() or (PAGES / name).read_text(encoding="utf-8") != text
        ]
        if stale:
            sys.exit(f"Out of date: {', '.join(stale)}. Run python scripts/docs_reference.py")
        print("Reference pages are up to date.")
        return
    PAGES.mkdir(parents=True, exist_ok=True)
    for name, text in pages.items():
        (PAGES / name).write_text(text, encoding="utf-8")
        print(f"wrote {PAGES / name}")


if __name__ == "__main__":
    main()
