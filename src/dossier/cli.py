"""Command line interface."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown

from dossier import __version__
from dossier.budget import Budget
from dossier.evals.cases import load_cases
from dossier.evals.render import compare, render_comparison, render_report
from dossier.evals.runner import EvalReport, RunScore, run_suite
from dossier.factory import AGENTS, BACKENDS, BUNDLED_SUITE, build_llm, build_search
from dossier.llm.anthropic_client import DEFAULT_MODEL
from dossier.research.report import render_markdown
from dossier.research.session import run_research
from dossier.trace_view import render_summary, render_timeline
from dossier.tracing import Event, load_trace

app = typer.Typer(
    help="A research agent on a hand-written harness: budgets, tracing, grounded citations, evals.",
    no_args_is_help=True,
    add_completion=False,
)
err = Console(stderr=True)
out = Console()


def _version(value: bool) -> None:
    if value:
        typer.echo(f"dossier {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
) -> None:
    pass


def _live(event: Event) -> None:
    """One concise line per event, on stderr, so stdout stays clean for the report."""
    d = event.data
    if event.type == "llm_call":
        err.print(
            f"[cyan]model #{d['step']}[/] [dim]{d['input_tokens'] + d['cache_read_tokens']:,} in · "
            f"{d['output_tokens']:,} out · ${d['cost_usd']:.4f} · {d['latency_s']:.1f}s[/]"
        )
        if d.get("thinking"):
            err.print(f"  [dim italic]{d['thinking'][:140].replace(chr(10), ' ')}[/]")
    elif event.type == "tool_call":
        args = json.dumps(d["input"], ensure_ascii=False)
        err.print(f"  [green]→[/] {d['name']} [dim]{args[:110]}[/]")
    elif event.type == "tool_result":
        if d["is_error"]:
            err.print(f"  [red]✗[/] {d['preview'][:140]}")
        else:
            err.print(f"  [dim]← {d['chars']:,} chars in {d['latency_s']:.2f}s[/]")
    elif event.type in ("nudge", "budget_warning", "loop_rejected"):
        err.print(f"  [yellow]{event.type.replace('_', ' ')}[/] [dim]{d}[/]")
    elif event.type == "run_end":
        colour = "green" if d["status"] == "completed" else "red"
        err.print(f"[bold {colour}]{d['status']}[/] [dim]{d['detail']}[/]")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The research question.")],
    backend: Annotated[
        str, typer.Option(help=f"Search backend: {', '.join(BACKENDS)}.")
    ] = "wikipedia",
    corpus: Annotated[
        Path | None, typer.Option(help="Folder of .md files for --backend corpus.")
    ] = None,
    agent: Annotated[str, typer.Option(help=f"Policy: {', '.join(AGENTS)}.")] = "claude",
    model: Annotated[str, typer.Option(help="Claude model id.")] = DEFAULT_MODEL,
    effort: Annotated[str, typer.Option(help="low | medium | high | xhigh | max")] = "high",
    max_steps: Annotated[int, typer.Option(help="Model calls allowed.")] = 25,
    max_cost: Annotated[float, typer.Option(help="USD ceiling for the run.")] = 2.0,
    max_seconds: Annotated[float, typer.Option(help="Wall-clock ceiling.")] = 600.0,
    runs_dir: Annotated[Path, typer.Option(help="Where run folders are written.")] = Path("runs"),
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="No live progress.")] = False,
) -> None:
    """Research a question and print a cited report."""
    search, fetcher = build_search(backend, corpus)
    llm = build_llm(agent, model, effort)
    budget = Budget(max_steps=max_steps, max_cost_usd=max_cost, max_seconds=max_seconds)
    outcome = run_research(
        question,
        llm,
        search,
        fetcher,
        budget=budget,
        runs_dir=runs_dir,
        listeners=None if quiet else [_live],
        today=date.today(),
    )
    out.print(Markdown(render_markdown(outcome.report)))
    if outcome.run_dir:
        err.print(f"[dim]run saved to {outcome.run_dir}[/]")
    raise typer.Exit(0 if outcome.result.ok and outcome.report.status == "complete" else 1)


@app.command()
def demo(
    question: Annotated[
        str, typer.Argument()
    ] = "When did Voyager 1 launch, and when did it enter interstellar space?",
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
) -> None:
    """Run offline: the extractive baseline over the bundled corpus. No API key, no network."""
    err.print(
        "[dim]Offline demo. The 'model' is a deterministic baseline policy, not an LLM; "
        "the harness (tools, budgets, tracing, citation checks) is the real one.[/]"
    )
    search, fetcher = build_search("corpus", None)
    outcome = run_research(
        question, build_llm("baseline"), search, fetcher, runs_dir=runs_dir, listeners=[_live]
    )
    out.print(Markdown(render_markdown(outcome.report)))
    if outcome.run_dir:
        err.print(f"[dim]run saved to {outcome.run_dir}; try: dossier trace {outcome.run_dir}[/]")


@app.command()
def trace(run_dir: Annotated[Path, typer.Argument(help="A run folder from `ask`.")]) -> None:
    """Show the timeline and cost/latency summary of a finished run."""
    path = run_dir / "trace.jsonl" if run_dir.is_dir() else run_dir
    if not path.exists():
        raise typer.BadParameter(f"no trace at {path}")
    events = load_trace(path)
    render_timeline(events, out)
    render_summary(events, out)


@app.command("eval")
def eval_(
    agent: Annotated[str, typer.Option(help=f"Policy: {', '.join(AGENTS)}.")] = "baseline",
    suite: Annotated[Path, typer.Option(help="Eval cases YAML.")] = BUNDLED_SUITE,
    corpus: Annotated[Path | None, typer.Option(help="Corpus folder (default: bundled).")] = None,
    repeats: Annotated[int, typer.Option(help="Runs per case (models are not deterministic).")] = 1,
    workers: Annotated[int, typer.Option(help="Parallel runs.")] = 1,
    model: Annotated[str, typer.Option()] = DEFAULT_MODEL,
    effort: Annotated[str, typer.Option()] = "high",
    max_cost: Annotated[float, typer.Option(help="USD ceiling per run.")] = 1.0,
    out_file: Annotated[Path | None, typer.Option("--out", help="Write results JSON here.")] = None,
    min_pass_rate: Annotated[float, typer.Option(help="Exit 1 below this pass rate.")] = 0.0,
) -> None:
    """Run the eval suite against an agent and report pass rate, steps, tokens and cost."""
    cases = load_cases(suite)
    search, fetcher = build_search("corpus", corpus)

    def progress(run: RunScore) -> None:
        mark = "[green]pass[/]" if run.passed else "[red]fail[/]"
        err.print(
            f"{mark} {run.case_id} [dim]#{run.repeat} {run.steps} steps, ${run.cost_usd:.3f}[/]"
        )

    report = run_suite(
        cases,
        lambda: build_llm(agent, model, effort),
        search,
        fetcher,
        suite=suite.stem,
        repeats=repeats,
        workers=workers,
        budget=Budget(max_cost_usd=max_cost),
        on_run=progress,
    )
    out.print(Markdown(render_report(report)))
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        err.print(f"[dim]results written to {out_file}[/]")
    if report.summary()["pass_rate"] < min_pass_rate:
        raise typer.Exit(1)


@app.command("eval-compare")
def eval_compare(
    old: Annotated[Path, typer.Argument(help="Earlier results JSON.")],
    new: Annotated[Path, typer.Argument(help="Later results JSON.")],
) -> None:
    """Compare two eval result files. Exits 1 if any case got worse."""
    a = EvalReport.from_dict(json.loads(old.read_text()))
    b = EvalReport.from_dict(json.loads(new.read_text()))
    comparison = compare(a, b)
    out.print(Markdown(render_comparison(comparison)))
    raise typer.Exit(1 if comparison.has_regressions else 0)


@app.command()
def tools(backend: Annotated[str, typer.Option()] = "corpus") -> None:
    """List the tools the agent is given, with their JSON schemas."""
    from dossier.research.tools import ResearchState, build_registry

    search, fetcher = build_search(backend, None)
    registry = build_registry(ResearchState("-"), search, fetcher)
    for definition in registry.definitions():
        out.print(f"[bold]{definition['name']}[/]  {definition['description']}")
        props = definition["input_schema"].get("properties", {})
        required = set(definition["input_schema"].get("required", []))
        for name, spec in props.items():
            flag = "required" if name in required else "optional"
            out.print(f"    {name} [dim]({spec.get('type', 'any')}, {flag})[/]")
