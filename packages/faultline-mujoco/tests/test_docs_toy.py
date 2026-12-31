"""Follow the quickstart and the tutorial as a new user would, one command after another."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import mujoco
import pytest

DOCS = Path(__file__).parents[3] / "website/src/content/docs/docs"
BLOCK = re.compile(r"(?:<!-- exit: (\d) -->\n)?```bash\n(.*?)```", flags=re.DOTALL)


def _run(command: str, folder: Path) -> subprocess.CompletedProcess[str]:
    path = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    environment = {k: v for k, v in os.environ.items() if not k.startswith("FAULTLINE_")}
    return subprocess.run(
        ["bash", "-c", command],
        cwd=folder,
        env={**environment, "PATH": path},
        capture_output=True,
        text=True,
        check=False,
    )


def _follow(page: str, folder: Path) -> str:
    """Run every command of a page. Returns everything it printed."""
    ids: dict[str, str] = {}
    printed: list[str] = []
    for expected, block in BLOCK.findall((DOCS / page).read_text(encoding="utf-8")):
        for line in block.strip().splitlines():
            command = re.sub(r"<([\w-]+)>", lambda m: ids[m[1]], line)
            result = _run(command, folder)
            output = result.stdout + result.stderr
            assert result.returncode == int(expected or 0), f"$ {command}\n{output}"
            printed.append(output)
            if found := re.search(r"^  ([0-9a-f]{12})  ep-\d+  FAIL", output, flags=re.MULTILINE):
                ids["capsule"] = found[1]
            if found := re.search(
                r"^smaller condition: ([0-9a-f]{12})", output, flags=re.MULTILINE
            ):
                ids["smaller-capsule"] = found[1]
    return "\n".join(printed)


def test_quickstart(tmp_path: Path) -> None:
    printed = _follow("quickstart.md", tmp_path)
    assert "policy_rerun: exact_execution_replay" in printed
    assert "action replay: exact_execution_replay" in printed


@pytest.mark.skipif(
    int(mujoco.__version__.split(".")[0]) < 4,
    reason="the toy policy fails more clean episodes on MuJoCo 3, so the numbers differ",
)
def test_tutorial(tmp_path: Path) -> None:
    printed = _follow("tutorial.md", tmp_path)
    for expected in (
        "remove camera_dy -> 0.0: failed again in 5/5, still fails",
        "light=0.08 -> light=0.17",
        "6 originals and 6 changed copies",
        "accepted: failed 40 -> 0 of 40",
        "Gate: passed",
        "Gate: blocked",
    ):
        assert expected in printed
