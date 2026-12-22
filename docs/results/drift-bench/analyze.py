"""Summarize the drift bench's JSON reports, by the rules in ../drift-bench-protocol.md.

Run from the repository root: ``python3 docs/results/drift-bench/analyze.py``. Standard library only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
# Conditions pooled for criterion 1. Condition 1 (same) is the control; async is reported apart.
CRITERION_1 = ("cpu", "cuda", "torch-2.14", "mujoco", "gpu-physics")


def wilson(hits: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_e: int, only_d: int) -> float:
    """Two-sided exact McNemar p-value: a binomial test on the discordant pairs."""
    n = only_e + only_d
    if n == 0:
        return 1.0
    k = min(only_e, only_d)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def recovered(c: dict, arm: str) -> bool:
    explained = c["e_confirmed_group"] is not None
    if arm == "e":
        return c["e_closed_loop"] or explained
    return c["d_closed_loop"] or (explained and c["d_diff_group"] == c["e_confirmed_group"])


def rate(hits: int, n: int) -> str:
    low, high = wilson(hits, n)
    return f"{hits}/{n} ({hits / n:.0%}; {low:.0%}-{high:.0%})" if n else "-"


def condition_rows(report: dict) -> list[str]:
    caps = report["capsules"]
    n = len(caps)
    tries = sum(c["attempts"] for c in caps)
    e = [recovered(c, "e") for c in caps]
    d = [recovered(c, "d") for c in caps]
    only_e = sum(x and not y for x, y in zip(e, d, strict=True))
    only_d = sum(y and not x for x, y in zip(e, d, strict=True))
    changes = ", ".join(f"{k}: {' | '.join(v)}" for k, v in report["setup_changes"].items())
    return [
        f"### {report['stack']} · {report['condition']}",
        "",
        f"Setup changes recorded by FaultLine: {changes or 'none'}",
        "",
        "| Arm | Reproduced (closed loop) | Open loop | Recovered |",
        "| --- | --- | --- | --- |",
        f"| A seed | {rate(sum(c['a_hits'] for c in caps), tries)} tries | | |",
        f"| B + initial state | {rate(sum(c['b_hits'] for c in caps), tries)} tries | | |",
        f"| C/D careful team | {rate(sum(c['d_closed_loop'] for c in caps), n)} "
        f"| {rate(sum(bool(c['d_open_loop']) for c in caps), n)} | {rate(sum(d), n)} |",
        f"| E FaultLine | {rate(sum(c['e_closed_loop'] for c in caps), n)} "
        f"| {rate(sum(bool(c['e_open_loop']) for c in caps), n)} | {rate(sum(e), n)} |",
        "",
        f"Paired E vs D: E only {only_e}, D only {only_d}, "
        f"exact McNemar p = {mcnemar_exact(only_e, only_d):.3g}.",
        "",
    ]


def bug_rows(report: dict) -> list[str]:
    rows = [
        f"### {report['stack']} · planted bugs",
        "",
        "| Bug | Expected layer | FaultLine's answers | Plain diff's answers | E named | D named |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for bug in report["bugs"]:
        if not bug["applicable"]:
            rows.append(f"| {bug['bug']} | - | not applicable: {bug['reason']} | | | |")
            continue
        e = ", ".join(str(t["e_layer"]) for t in bug["trials"])
        d = ", ".join(str(t["d_layer"]) for t in bug["trials"])
        rows.append(
            f"| {bug['bug']} | {' / '.join(bug['expected_layers'])} | {e} | {d} "
            f"| {'yes' if bug['e_named'] else 'no'} | {'yes' if bug['d_named'] else 'no'} |"
        )
    rows += [
        "",
        f"Named: FaultLine {report['e_named']} of {report['applicable']}, "
        f"plain diff {report['d_named']} of {report['applicable']}.",
        "",
    ]
    return rows


def main() -> int:
    lines: list[str] = []
    pooled_e = pooled_d = pooled_n = 0
    bug_totals: list[tuple[int, int, int]] = []
    for path in sorted(HERE.glob("*.json")):
        report = json.loads(path.read_text())
        if "bugs" in report:
            lines += bug_rows(report)
            bug_totals.append((report["e_named"], report["d_named"], report["applicable"]))
            continue
        lines += condition_rows(report)
        if report["condition"] in CRITERION_1:
            caps = report["capsules"]
            pooled_n += len(caps)
            pooled_e += sum(recovered(c, "e") for c in caps)
            pooled_d += sum(recovered(c, "d") for c in caps)
    lines.append("### Decision inputs")
    lines.append("")
    if pooled_n:
        gap = (pooled_e - pooled_d) / pooled_n
        lines.append(
            f"- Criterion 1 (pooled {', '.join(CRITERION_1)}): E {rate(pooled_e, pooled_n)}, "
            f"D {rate(pooled_d, pooled_n)}; gap {gap:+.0%} (needs at least +20 points)."
        )
    for e, d, n in bug_totals:
        lines.append(f"- Criterion 2: FaultLine named {e} of {n}, the plain diff {d} of {n}.")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
