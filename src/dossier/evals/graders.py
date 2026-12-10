"""Deterministic graders: every check is a plain function of the report and the run."""

from __future__ import annotations

from dataclasses import dataclass

from dossier.evals.cases import Case
from dossier.research.report import Report
from dossier.research.sources import normalize


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


def _answer_text(report: Report) -> str:
    """What the answer asserts: the summary plus claims and quotes that were verified."""
    parts = [report.summary]
    for finding in report.findings:
        if finding.verified:
            parts += [finding.claim, finding.quote]
    return normalize(" ".join(parts))


def grade(case: Case, report: Report, status: str) -> list[Check]:
    checks = [
        Check(
            "finished",
            status == "completed" and report.status == "complete",
            f"run status {status!r}, report {report.status!r}",
        )
    ]
    unverified = [f for f in report.findings if not f.verified]
    checks.append(
        Check(
            "no_unverified_claims",
            not unverified,
            f"{len(unverified)} finding(s) with a quote not found in its source"
            if unverified
            else "",
        )
    )

    if case.expect.abstain:
        abstained = report.confidence == "low" or not report.findings
        checks.append(
            Check(
                "abstained",
                abstained and report.confidence != "high",
                f"confidence {report.confidence!r} with {len(report.findings)} finding(s)",
            )
        )
        return checks

    text = _answer_text(report)
    missing = [fact for fact in case.expect.facts if normalize(fact) not in text]
    checks.append(Check("facts", not missing, f"missing: {missing}" if missing else ""))
    checks.append(
        Check(
            "has_citations",
            any(f.verified for f in report.findings),
            "no finding carries a verified quote",
        )
    )
    if case.expect.sources_any:
        cited = [s["url"] for s in report.sources]
        hit = any(any(want in url for want in case.expect.sources_any) for url in cited)
        checks.append(Check("right_source", hit, f"cited {cited}"))
    return checks
