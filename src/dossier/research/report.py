"""The structured result of a research run, and how it is rendered."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from dossier.research.sources import SourceRegistry


@dataclass
class Finding:
    claim: str
    source_id: str
    quote: str
    verified: bool
    problem: str = ""


@dataclass
class Report:
    question: str
    summary: str
    findings: list[Finding]
    confidence: str = "medium"
    limitations: str = ""
    sources: list[dict[str, str]] = field(default_factory=list)
    status: str = "complete"  # complete | partial
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def verified_count(self) -> int:
        return sum(f.verified for f in self.findings)


def render_markdown(report: Report) -> str:
    lines = [f"# {report.question}", ""]
    if report.status == "partial":
        lines += [f"> **Partial result.** {report.note}", ""]
    lines += [report.summary.strip(), ""]

    if report.findings:
        lines += ["## Findings", ""]
        for finding in report.findings:
            mark = "" if finding.verified else " ⚠️ *quote could not be verified*"
            lines.append(f"- {finding.claim} [{finding.source_id}]{mark}")
            lines.append(f'  > "{finding.quote.strip()}"')
        lines.append("")

    lines += [
        f"**Confidence:** {report.confidence}  ",
        f"**Evidence:** {report.verified_count} of {len(report.findings)} findings "
        "backed by a verified quote",
        "",
    ]
    if report.limitations:
        lines += ["## Limitations", "", report.limitations.strip(), ""]
    if report.sources:
        lines += ["## Sources", ""]
        lines += [f"- [{s['id']}] {s['title']} — <{s['url']}>" for s in report.sources]
        lines.append("")
    return "\n".join(lines)


def cited_sources(findings: list[Finding], registry: SourceRegistry) -> list[dict[str, str]]:
    """Sources that findings point at, in id order. Unknown ids are skipped."""
    wanted = {f.source_id.strip().upper() for f in findings}
    return [s.public() for s in registry.all() if s.id in wanted]
