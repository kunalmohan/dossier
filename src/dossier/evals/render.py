"""Markdown rendering and run-to-run comparison for eval reports."""

from __future__ import annotations

from dataclasses import dataclass, field

from dossier.evals.runner import EvalReport


def render_report(report: EvalReport) -> str:
    s = report.summary()
    lines = [
        f"## Eval: {report.suite} — {report.agent}",
        "",
        f"{s['cases']} cases x {report.repeats} run(s). "
        f"**Pass rate {s['pass_rate']:.0%}**, "
        f"mean {s['mean_steps']:.1f} steps, {s['mean_tokens']:,.0f} tokens, "
        f"{s['mean_seconds']:.1f}s per run, total cost ${s['total_cost_usd']:.2f}.",
        "",
        "| Case | Pass | Steps | Tool calls | Tokens | Cost | Failed checks |",
        "|---|---|---|---|---|---|---|",
    ]
    for case_id, runs in report.by_case().items():
        passed = sum(r.passed for r in runs)
        failed = sorted({c["name"] for r in runs for c in r.checks if not c["passed"]})
        crashed = [r.error for r in runs if r.status == "crashed"]
        n = len(runs)
        lines.append(
            f"| {case_id} | {passed}/{n} | {sum(r.steps for r in runs) / n:.1f} "
            f"| {sum(r.tool_calls for r in runs) / n:.1f} "
            f"| {sum(r.tokens for r in runs) / n:,.0f} | ${sum(r.cost_usd for r in runs) / n:.3f} "
            f"| {', '.join(failed + crashed) or '—'} |"
        )
    if s["failed_checks"]:
        lines += [
            "",
            "Failed checks across all runs: "
            + ", ".join(f"{name} x{n}" for name, n in sorted(s["failed_checks"].items())),
        ]
    return "\n".join(lines) + "\n"


@dataclass
class Comparison:
    old: str
    new: str
    regressions: list[tuple[str, float, float]] = field(default_factory=list)
    improvements: list[tuple[str, float, float]] = field(default_factory=list)
    unchanged: int = 0
    only_in_old: list[str] = field(default_factory=list)
    only_in_new: list[str] = field(default_factory=list)
    pass_rate: tuple[float, float] = (0.0, 0.0)
    cost: tuple[float, float] = (0.0, 0.0)
    tokens: tuple[float, float] = (0.0, 0.0)

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressions)


def compare(old: EvalReport, new: EvalReport) -> Comparison:
    result = Comparison(old.agent, new.agent)
    old_cases, new_cases = old.by_case(), new.by_case()
    result.only_in_old = sorted(set(old_cases) - set(new_cases))
    result.only_in_new = sorted(set(new_cases) - set(old_cases))
    for case_id in old_cases.keys() & new_cases.keys():
        a, b = old.case_pass_rate(case_id), new.case_pass_rate(case_id)
        if b < a:
            result.regressions.append((case_id, a, b))
        elif b > a:
            result.improvements.append((case_id, a, b))
        else:
            result.unchanged += 1
    result.regressions.sort()
    result.improvements.sort()
    so, sn = old.summary(), new.summary()
    result.pass_rate = (so["pass_rate"], sn["pass_rate"])
    result.cost = (so["total_cost_usd"], sn["total_cost_usd"])
    result.tokens = (so["mean_tokens"], sn["mean_tokens"])
    return result


def render_comparison(c: Comparison) -> str:
    lines = [
        f"## {c.old} → {c.new}",
        "",
        f"Pass rate {c.pass_rate[0]:.0%} → {c.pass_rate[1]:.0%}; "
        f"mean tokens {c.tokens[0]:,.0f} → {c.tokens[1]:,.0f}; "
        f"cost ${c.cost[0]:.2f} → ${c.cost[1]:.2f}.",
        "",
    ]
    for title, rows in (("Regressions", c.regressions), ("Improvements", c.improvements)):
        if rows:
            lines.append(f"**{title}**")
            lines += [f"- {case}: {a:.0%} → {b:.0%}" for case, a, b in rows]
            lines.append("")
    lines.append(f"{c.unchanged} case(s) unchanged.")
    if c.only_in_old:
        lines.append(f"Only in old: {', '.join(c.only_in_old)}")
    if c.only_in_new:
        lines.append(f"Only in new: {', '.join(c.only_in_new)}")
    return "\n".join(lines) + "\n"
