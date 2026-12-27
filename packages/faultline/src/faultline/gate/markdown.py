"""A gate report as Markdown, for the summary page of a CI run."""

from __future__ import annotations

from faultline.schema import GateReport, GateVerdict

_HEADLINES = {
    None: "📊 Reported",
    GateVerdict.PASSED: "✅ Passed",
    GateVerdict.BLOCKED: "❌ Blocked",
    GateVerdict.CANNOT_TELL: "⚠️ Cannot tell",
}


def _cell(text: str) -> str:
    """Names and error messages must not break the table."""
    return " ".join(text.split()).replace("|", "\\|").replace("<", "&lt;")


def _row(*cells: str) -> str:
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def render_markdown(report: GateReport) -> str:
    lines = [
        f"## FaultLine gate: {_HEADLINES[report.verdict]}",
        "",
        f"Checkpoint `{report.candidate.checkpoint}` on stack `{report.stack}`, "
        f"compared with `{report.reference.checkpoint}`.",
        "",
        "| Check | Result | Details |",
        "| --- | --- | --- |",
    ]
    for case in report.cases:
        notes = f" (changed since the fix: {', '.join(case.notes)})" if case.notes else ""
        lines.append(_row(case.name, _HEADLINES[case.verdict], case.reason + notes))
    if not report.cases:
        lines.append(
            _row("Fixed failures", _HEADLINES[GateVerdict.CANNOT_TELL], "no fixed case to test")
        )
    lines.append(_row("Clean episodes", _HEADLINES[report.clean.verdict], report.clean.reason))
    if report.not_run:
        lines += ["", "Not run:", ""]
        lines += [f"- {_cell(o.name)}: {_cell(o.reason)}" for o in report.not_run]
    return "\n".join(lines) + "\n"
