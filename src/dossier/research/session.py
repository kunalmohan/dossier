"""One research run, end to end: build the tools, run the agent, write everything down."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from dossier.agent import Agent, AgentConfig, RunResult
from dossier.artifacts import ArtifactStore
from dossier.budget import Budget
from dossier.llm.base import LLMClient
from dossier.research.fetch import PageFetcher
from dossier.research.prompts import system_prompt
from dossier.research.report import Report, render_markdown
from dossier.research.search import SearchBackend
from dossier.research.tools import TERMINAL_TOOL, ResearchState, build_registry, salvage_report
from dossier.serialize import to_jsonable
from dossier.tracing import Event, Tracer


@dataclass
class ResearchOutcome:
    report: Report
    result: RunResult
    state: ResearchState
    run_dir: Path | None


def _slug(text: str, limit: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit] or "run"


def make_run_dir(base: Path, question: str, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    path = base / f"{stamp}-{_slug(question)}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def run_research(
    question: str,
    llm: LLMClient,
    search: SearchBackend,
    fetcher: PageFetcher,
    *,
    budget: Budget | None = None,
    runs_dir: Path | None = Path("runs"),
    listeners: list[Callable[[Event], None]] | None = None,
    today: date | None = None,
    max_result_chars: int = 8000,
    sleep: Callable[[float], None] = time.sleep,
) -> ResearchOutcome:
    run_dir = make_run_dir(runs_dir, question) if runs_dir else None
    state = ResearchState(question=question)
    registry = build_registry(
        state,
        search,
        fetcher,
        artifacts=ArtifactStore(run_dir / "artifacts") if run_dir else None,
        max_result_chars=max_result_chars,
        sleep=sleep,
    )
    tracer = Tracer(run_dir / "trace.jsonl" if run_dir else None, listeners=listeners)
    config = AgentConfig(
        system_prompt=system_prompt(today),
        budget=budget or Budget(),
        terminal_tool=TERMINAL_TOOL,
    )
    try:
        result = Agent(llm, registry, config, tracer).run(question)
    finally:
        tracer.close()

    report = _final_report(state, result)
    if run_dir:
        _write_artifacts(run_dir, question, llm.model, tracer, result, report, state)
    return ResearchOutcome(report, result, state, run_dir)


def _final_report(state: ResearchState, result: RunResult) -> Report:
    if state.report is not None:
        return state.report
    if result.status == "completed" and result.final_text:
        # The model answered in prose and never called submit_report: keep the text, but
        # say plainly that nothing in it was checked against a source.
        return Report(
            question=state.question,
            summary=result.final_text,
            findings=[],
            confidence="low",
            limitations="The agent answered without submitting cited findings, so no claim "
            "in this answer was verified against a source.",
            sources=[s.public() for s in state.sources.all()],
            status="partial",
            note="Answer is unverified.",
        )
    return salvage_report(state, result.detail or result.status)


def _write_artifacts(
    run_dir: Path,
    question: str,
    model: str,
    tracer: Tracer,
    result: RunResult,
    report: Report,
    state: ResearchState,
) -> None:
    (run_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    (run_dir / "report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    (run_dir / "sources.json").write_text(
        json.dumps([{**s.public(), "chars": len(s.text)} for s in state.sources.all()], indent=2),
        encoding="utf-8",
    )
    (run_dir / "transcript.json").write_text(
        json.dumps(to_jsonable(result.messages), indent=2), encoding="utf-8"
    )
    meta = {
        "question": question,
        "model": model,
        "started_at": tracer.started_at,
        "status": result.status,
        "detail": result.detail,
        "report_status": report.status,
        "stats": result.stats,
        "searches": state.searches,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
