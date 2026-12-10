"""Run an eval suite and summarise it."""

from __future__ import annotations

import statistics
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from dossier.budget import Budget
from dossier.evals.cases import Case
from dossier.evals.graders import grade
from dossier.llm.base import LLMClient
from dossier.research.fetch import PageFetcher
from dossier.research.search import SearchBackend
from dossier.research.session import run_research


@dataclass
class RunScore:
    case_id: str
    repeat: int
    passed: bool
    checks: list[dict[str, Any]]
    status: str
    steps: int
    tool_calls: int
    tokens: int
    cost_usd: float
    seconds: float
    answer: str
    error: str = ""


@dataclass
class EvalReport:
    agent: str
    suite: str
    started_at: str
    repeats: int
    runs: list[RunScore] = field(default_factory=list)

    # ---------------------------------------------------------------- aggregates

    def by_case(self) -> dict[str, list[RunScore]]:
        grouped: dict[str, list[RunScore]] = {}
        for run in self.runs:
            grouped.setdefault(run.case_id, []).append(run)
        return grouped

    def case_pass_rate(self, case_id: str) -> float:
        runs = self.by_case()[case_id]
        return sum(r.passed for r in runs) / len(runs)

    def summary(self) -> dict[str, Any]:
        runs = self.runs
        failed_checks: Counter[str] = Counter()
        for run in runs:
            for check in run.checks:
                if not check["passed"]:
                    failed_checks[check["name"]] += 1
        n = len(runs) or 1
        return {
            "runs": len(runs),
            "cases": len(self.by_case()),
            "pass_rate": sum(r.passed for r in runs) / n,
            "mean_steps": statistics.fmean(r.steps for r in runs) if runs else 0,
            "mean_tool_calls": statistics.fmean(r.tool_calls for r in runs) if runs else 0,
            "mean_tokens": statistics.fmean(r.tokens for r in runs) if runs else 0,
            "total_cost_usd": sum(r.cost_usd for r in runs),
            "mean_seconds": statistics.fmean(r.seconds for r in runs) if runs else 0,
            "failed_checks": dict(failed_checks),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "suite": self.suite,
            "started_at": self.started_at,
            "repeats": self.repeats,
            "summary": self.summary(),
            "runs": [asdict(r) for r in self.runs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalReport:
        report = cls(data["agent"], data["suite"], data["started_at"], data["repeats"])
        report.runs = [RunScore(**r) for r in data["runs"]]
        return report


def run_suite(
    cases: list[Case],
    make_llm: Callable[[], LLMClient],
    search: SearchBackend,
    fetcher: PageFetcher,
    *,
    suite: str = "suite",
    repeats: int = 1,
    workers: int = 1,
    budget: Budget | None = None,
    on_run: Callable[[RunScore], None] | None = None,
) -> EvalReport:
    llm_name = make_llm().model
    report = EvalReport(llm_name, suite, datetime.now().isoformat(timespec="seconds"), repeats)

    def one(job: tuple[Case, int]) -> RunScore:
        case, repeat = job
        started = time.monotonic()
        base = budget or Budget()
        case_budget = Budget(
            max_steps=case.max_steps,
            max_tool_calls=base.max_tool_calls,
            max_total_tokens=base.max_total_tokens,
            max_cost_usd=base.max_cost_usd,
            max_seconds=base.max_seconds,
            warn_at=base.warn_at,
        )
        try:
            outcome = run_research(
                case.question,
                make_llm(),
                search,
                fetcher,
                budget=case_budget,
                runs_dir=None,
            )
        except Exception as exc:  # one broken run must not sink the suite
            score = RunScore(
                case.id, repeat, False, [], "crashed", 0, 0, 0, 0.0, 0.0, "", repr(exc)
            )
        else:
            checks = grade(case, outcome.report, outcome.result.status)
            stats = outcome.result.stats
            score = RunScore(
                case_id=case.id,
                repeat=repeat,
                passed=all(c.passed for c in checks),
                checks=[asdict(c) for c in checks],
                status=outcome.result.status,
                steps=stats["steps"],
                tool_calls=stats["tool_calls"],
                tokens=stats["tokens"],
                cost_usd=stats["cost_usd"],
                seconds=round(time.monotonic() - started, 3),
                answer=outcome.report.summary[:300],
            )
        if on_run:
            on_run(score)
        return score

    jobs = [(case, r) for case in cases for r in range(repeats)]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            report.runs = list(pool.map(one, jobs))
    else:
        report.runs = [one(job) for job in jobs]
    return report
