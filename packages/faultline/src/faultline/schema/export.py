"""Generate JSON Schemas for the public contracts (ADR 0002)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from faultline.schema._base import SCHEMA_VERSION
from faultline.schema.conformance import ConformanceReport
from faultline.schema.divergence import Calibration, DivergenceReport
from faultline.schema.gate import GateReport
from faultline.schema.manifest import CapsuleManifest
from faultline.schema.minimization import MinimizationReport
from faultline.schema.perturbation import PerturbationSpace
from faultline.schema.records import InferenceRecord, StepRecord
from faultline.schema.repair import RepairLineage, RepairPlan, VerificationReport
from faultline.schema.reproduction import ReproductionResult
from faultline.schema.validation import Baseline, ValidationReport

SCHEMA_BASE_URL = "https://raw.githubusercontent.com/SabariIyyappan/FaultLine/main/schemas"

PUBLIC_CONTRACTS: dict[str, type[BaseModel]] = {
    "capsule-manifest": CapsuleManifest,
    "step-record": StepRecord,
    "inference-record": InferenceRecord,
    "reproduction-result": ReproductionResult,
    "divergence-report": DivergenceReport,
    "perturbation-space": PerturbationSpace,
    "calibration": Calibration,
    "conformance-report": ConformanceReport,
    "baseline": Baseline,
    "validation-report": ValidationReport,
    "minimization-report": MinimizationReport,
    "repair-plan": RepairPlan,
    "repair-lineage": RepairLineage,
    "verification-report": VerificationReport,
    "gate-report": GateReport,
}


def render_schemas() -> dict[str, str]:
    """Map of file name to JSON Schema text for every public contract."""
    rendered: dict[str, str] = {}
    for name, model in PUBLIC_CONTRACTS.items():
        schema = model.model_json_schema()
        schema["$id"] = f"{SCHEMA_BASE_URL}/{name}.schema.json"
        schema["x-faultline-schema-version"] = SCHEMA_VERSION
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        rendered[f"{name}.schema.json"] = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    return rendered


def write_schemas(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for file_name, text in render_schemas().items():
        path = out_dir / file_name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def stale_schemas(out_dir: Path) -> list[str]:
    """File names whose on-disk content differs from the generated schema, or that are missing."""
    stale: list[str] = []
    for file_name, text in render_schemas().items():
        path = out_dir / file_name
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(file_name)
    return stale
