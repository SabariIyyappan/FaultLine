"""Choose which demonstrations to copy and how to change them (ADR 0018)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from faultline.adapters import DemoCopy, Demonstrations
from faultline.ids import content_id
from faultline.schema import AxisKind, PerturbationPoint, RepairLineage, RepairPlan


class PrepareError(ValueError):
    """Training data cannot be made for this plan."""


def sample_values(plan: RepairPlan, rng: np.random.Generator) -> dict[str, float | int]:
    """One change, drawn evenly from the plan's training ranges."""
    values: dict[str, float | int] = {}
    for item in plan.training_ranges:
        if plan.space.axis(item.axis).kind is AxisKind.DISCRETE:
            values[item.axis] = int(rng.integers(int(item.low), int(item.high) + 1))
        else:
            values[item.axis] = float(rng.uniform(item.low, item.high))
    return values


def changed_copies(demos: int, clean_fraction: float) -> int:
    """How many changed copies to add to ``demos`` originals."""
    if clean_fraction <= 0:
        raise PrepareError("every original is kept, so the plan needs a clean share above 0")
    return round(demos * (1 - clean_fraction) / clean_fraction)


def choose_copies(plan: RepairPlan, demos: int) -> list[DemoCopy]:
    """Every original once, plus changed copies. Copies of one demonstration are neighbours."""
    if demos < 1:
        raise PrepareError("there are no demonstrations")
    rng = np.random.default_rng(int(content_id(plan)[:12], 16))
    copies = [DemoCopy(demo, {}) for demo in range(demos)]
    for i in range(changed_copies(demos, plan.clean_fraction)):
        values = sample_values(plan, rng)
        if not plan.trains_on(PerturbationPoint(values=dict(values))):
            raise PrepareError(f"{values} lies outside the plan")
        copies.append(DemoCopy(i % demos, values))
    return sorted(copies, key=lambda copy: copy.demo)


def prepare_data(plan: RepairPlan, demonstrations: Demonstrations, out_dir: Path) -> RepairLineage:
    """Have the stack write the plan's training data to ``out_dir``, and say where it came from."""
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise PrepareError(f"{out_dir} is not an empty directory")
    demos = demonstrations.count()
    copies = choose_copies(plan, demos)
    out_dir.mkdir(parents=True, exist_ok=True)
    demonstrations.write(copies, out_dir)
    lineage = RepairLineage(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        plan_id=content_id(plan),
        backend=plan.stack,
        source_data=demonstrations.source,
        source_revision=demonstrations.revision,
        method="demonstrations, copied with other "
        + ", ".join(r.axis for r in plan.training_ranges),
        capsules=tuple(t.capsule_id for t in plan.targets),
        examples=len(copies),
        clean_fraction=demos / len(copies),
        settings={"clean_episodes": demos, "edited_episodes": len(copies) - demos},
    )
    (out_dir / "lineage.json").write_text(
        lineage.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return lineage
