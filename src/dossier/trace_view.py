"""Human-readable views of a trace: a timeline and a run summary."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text


def _short(value: Any, limit: int = 70) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    llm = [e for e in events if e["type"] == "llm_call"]
    results = [e for e in events if e["type"] == "tool_result"]
    calls = {e["id"]: e for e in events if e["type"] == "tool_call"}
    by_tool: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "errors": 0, "seconds": 0.0}
    )
    for r in results:
        row = by_tool[r["name"]]
        row["calls"] += 1
        row["errors"] += bool(r["is_error"])
        row["seconds"] += r["latency_s"]
    end = next((e for e in reversed(events) if e["type"] == "run_end"), {})
    model_seconds = sum(e["latency_s"] for e in llm)
    return {
        "status": end.get("status", "unfinished"),
        "detail": end.get("detail", ""),
        "wall_seconds": end.get("elapsed_s", events[-1]["t"] if events else 0.0),
        "model_seconds": model_seconds,
        "tool_seconds": sum(r["latency_s"] for r in results),
        "steps": len(llm),
        "tool_calls": len(calls),
        "input_tokens": sum(e["input_tokens"] for e in llm),
        "output_tokens": sum(e["output_tokens"] for e in llm),
        "cache_read_tokens": sum(e["cache_read_tokens"] for e in llm),
        "cost_usd": sum(e["cost_usd"] for e in llm),
        "by_tool": dict(by_tool),
        "slowest_tool": max(results, key=lambda r: r["latency_s"], default=None),
    }


def render_timeline(events: list[dict[str, Any]], console: Console) -> None:
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("t", justify="right", style="dim")
    table.add_column("event")
    table.add_column("detail", overflow="fold")
    calls: dict[str, dict[str, Any]] = {}
    for e in events:
        kind, t = e["type"], f"{e['t']:.1f}s"
        if kind == "run_start":
            table.add_row(t, Text("start", style="bold"), _short(e["task"], 90))
        elif kind == "llm_call":
            tokens_in = e["input_tokens"] + e["cache_read_tokens"]
            tokens = f"{tokens_in:,} in / {e['output_tokens']:,} out"
            extra = f" · cached {e['cache_read_tokens']:,}" if e["cache_read_tokens"] else ""
            cost = f"${e['cost_usd']:.4f} · {e['latency_s']:.1f}s · {e['stop_reason']}"
            table.add_row(t, Text(f"model #{e['step']}", style="cyan"), f"{tokens}{extra} · {cost}")
            if e.get("thinking"):
                table.add_row("", Text("  thinking", style="dim"), _short(e["thinking"], 100))
            if e.get("text"):
                table.add_row("", Text("  says", style="dim"), _short(e["text"], 100))
        elif kind == "tool_call":
            calls[e["id"]] = e
            table.add_row(t, Text("  call", style="green"), f"{e['name']} {_short(e['input'])}")
        elif kind == "tool_result":
            style = "red" if e["is_error"] else "dim"
            flag = " (truncated)" if e["truncated"] else ""
            label = "  error" if e["is_error"] else "  result"
            body = e["preview"] if e["is_error"] else f"{e['chars']:,} chars{flag}"
            table.add_row(t, Text(label, style=style), f"{_short(body)} · {e['latency_s']:.2f}s")
        elif kind in ("nudge", "budget_warning", "loop_rejected", "llm_error"):
            detail = {k: v for k, v in e.items() if k not in ("seq", "t", "type")}
            table.add_row(t, Text(kind.replace("_", " "), style="yellow"), _short(detail))
        elif kind == "run_end":
            style = "green" if e["status"] == "completed" else "red"
            table.add_row(
                t, Text(f"end: {e['status']}", style=f"bold {style}"), e.get("detail", "")
            )
    console.print(table)


def render_summary(events: list[dict[str, Any]], console: Console) -> None:
    s = summarize(events)
    console.print(
        f"\n[bold]{s['status']}[/] · {s['steps']} model calls · {s['tool_calls']} tool calls · "
        f"{s['input_tokens'] + s['cache_read_tokens']:,} in "
        f"({s['cache_read_tokens']:,} cached) / {s['output_tokens']:,} out tokens · "
        f"${s['cost_usd']:.4f}"
    )
    console.print(
        f"time: {s['wall_seconds']:.1f}s total, {s['model_seconds']:.1f}s in the model, "
        f"{s['tool_seconds']:.1f}s in tools"
    )
    if s["by_tool"]:
        table = Table(header_style="bold", box=None, pad_edge=False)
        for col in ("tool", "calls", "errors", "seconds"):
            table.add_column(col, justify="left" if col == "tool" else "right")
        for name, row in sorted(s["by_tool"].items()):
            table.add_row(
                name, str(int(row["calls"])), str(int(row["errors"])), f"{row['seconds']:.2f}"
            )
        console.print(table)
