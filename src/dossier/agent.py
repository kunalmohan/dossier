"""The agent loop.

This is the harness: the code around the model that decides what happens each turn.
It is deliberately small and explicit.

    while budget remains:
        ask the model
        if it wants tools -> run them (in parallel), feed every result back in one message
        if it is done     -> stop
        if it is stuck    -> nudge, then stop

Design rules the loop keeps:

* **History is append-only.** Assistant content is stored exactly as the provider
  returned it (thinking blocks included) and nothing earlier is ever edited or
  summarised, which keeps prompt caching effective and thinking blocks valid. Context is
  controlled at the source instead: oversized tool output is truncated into artifacts.
* **Every ``tool_use`` gets a ``tool_result``**, always, even for rejected, truncated or
  failed calls. A dangling tool call is a hard API error.
* **Limits end the run cleanly.** Budgets, loop detection and a full context window are
  statuses on the result, not exceptions, and the partial work is still returned.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

from dossier.budget import Budget, BudgetTracker
from dossier.llm.base import LLMClient, LLMError
from dossier.pricing import cost_usd, is_priced
from dossier.tools.registry import ToolRegistry
from dossier.tracing import Tracer
from dossier.types import LLMResponse, Message, ToolCall, ToolResult

Status = Literal[
    "completed",  # a terminal tool succeeded, or the model finished on its own
    "budget_exhausted",
    "loop_detected",
    "context_full",
    "refused",
    "error",
]


@dataclass
class AgentConfig:
    system_prompt: str
    budget: Budget = field(default_factory=Budget)
    max_tokens: int = 16_000  # per model response
    max_context_tokens: int = 180_000  # stop before a single request gets this large
    # The same call (name + arguments) this many times is a loop; the call is refused.
    repeat_limit: int = 3
    # After this many refused repeats the run is stopped.
    max_loop_rejections: int = 3
    # If a terminal tool is named, a model that stops without calling it is nudged.
    terminal_tool: str | None = None
    max_finish_nudges: int = 2


@dataclass
class RunResult:
    status: Status
    final_text: str
    steps: int
    stats: dict[str, Any]
    messages: list[Message]
    detail: str = ""
    terminal_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "completed"


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        config: AgentConfig,
        tracer: Tracer | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.config = config
        self.tracer = tracer or Tracer()
        self._clock = clock

    # ------------------------------------------------------------------ public

    def run(self, task: str) -> RunResult:
        cfg = self.config
        tracker = BudgetTracker(cfg.budget, clock=self._clock)
        messages: list[Message] = [{"role": "user", "content": task}]
        seen_calls: Counter[str] = Counter()
        loop_rejections = 0
        finish_nudges = 0
        last_text = ""
        tool_defs = self.tools.definitions()

        self.tracer.emit(
            "run_start",
            task=task,
            model=self.llm.model,
            tools=[d["name"] for d in tool_defs],
            budget=cfg.budget.__dict__,
        )

        def finish(status: Status, text: str, detail: str = "", meta: dict | None = None):
            stats = {**tracker.snapshot(), "priced": is_priced(self.llm.model)}
            self.tracer.emit("run_end", status=status, detail=detail, **stats)
            return RunResult(status, text, tracker.steps, stats, messages, detail, meta or {})

        while True:
            exhausted = tracker.exhausted()
            if exhausted:
                detail = f"{exhausted.limit}: {exhausted.detail}"
                return finish("budget_exhausted", last_text, detail)

            started = self._clock()
            try:
                response = self.llm.complete(
                    system=cfg.system_prompt,
                    messages=messages,
                    tools=tool_defs,
                    max_tokens=cfg.max_tokens,
                )
            except LLMError as exc:
                self.tracer.emit("llm_error", error=str(exc))
                return finish("error", last_text, f"model call failed: {exc}")

            cost = cost_usd(response.model or self.llm.model, response.usage)
            tracker.record_step(response.usage, cost)
            self._trace_llm(tracker.steps, response, cost, self._clock() - started)
            last_text = response.text or last_text

            if response.stop_reason == "refusal":
                category = response.refusal_category or "unspecified"
                return finish("refused", last_text, f"model refused ({category})")

            messages.append({"role": "assistant", "content": response.raw_content})

            context_tokens = (
                response.usage.input_tokens
                + response.usage.cache_read_tokens
                + response.usage.cache_write_tokens
            )
            if context_tokens > cfg.max_context_tokens:
                return finish("context_full", last_text, f"{context_tokens} tokens in context")

            if response.stop_reason == "pause_turn":
                continue

            if response.stop_reason == "other":
                return finish("error", last_text, "unexpected stop reason")

            if not response.tool_calls:
                if response.stop_reason == "max_tokens":
                    messages.append(
                        {
                            "role": "user",
                            "content": "Your reply was cut off by the output limit. "
                            "Continue, and be more concise.",
                        }
                    )
                    self.tracer.emit("nudge", reason="max_tokens")
                    continue
                if cfg.terminal_tool and finish_nudges < cfg.max_finish_nudges:
                    finish_nudges += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Finish by calling the {cfg.terminal_tool} tool with "
                            "your answer. Do not reply with plain text.",
                        }
                    )
                    self.tracer.emit("nudge", reason="missing_terminal_tool", n=finish_nudges)
                    continue
                return finish("completed", response.text, "model finished without a tool call")

            # --- tool turn -------------------------------------------------------
            cut_off = response.stop_reason == "max_tokens"
            results, loop_rejections, aborted = self._run_tools(
                response, seen_calls, loop_rejections, truncated=cut_off
            )
            tracker.record_tool_calls(len(response.tool_calls))

            blocks: list[dict[str, Any]] = [
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": result.content,
                    **({"is_error": True} if result.is_error else {}),
                }
                for call, result in results
            ]
            reminder = tracker.should_warn()
            if reminder:
                self.tracer.emit("budget_warning", detail=reminder)
                blocks.append(
                    {
                        "type": "text",
                        "text": f"[harness] Budget notice: {reminder}. Wrap up now and "
                        "submit your answer with what you have.",
                    }
                )
            messages.append({"role": "user", "content": blocks})

            terminal = next(
                (r for _, r in results if not r.is_error and r.meta.get("terminal")),
                None,
            )
            if terminal is not None:
                detail = "terminal tool succeeded"
                return finish("completed", terminal.content, detail, terminal.meta)
            if aborted:
                return finish(
                    "loop_detected",
                    last_text,
                    f"{loop_rejections} repeated tool calls were refused",
                )

    # ----------------------------------------------------------------- helpers

    def _run_tools(
        self,
        response: LLMResponse,
        seen: Counter[str],
        loop_rejections: int,
        truncated: bool,
    ) -> tuple[list[tuple[ToolCall, ToolResult]], int, bool]:
        cfg = self.config
        plan: list[tuple[ToolCall, ToolResult | None]] = []
        for call in response.tool_calls:
            self.tracer.emit("tool_call", id=call.id, name=call.name, input=call.input)
            if truncated:
                plan.append(
                    (call, ToolResult("Output was cut off before this call finished; retry.", True))
                )
                continue
            signature = f"{call.name}:{json.dumps(call.input, sort_keys=True, default=str)}"
            seen[signature] += 1
            if seen[signature] > cfg.repeat_limit:
                loop_rejections += 1
                self.tracer.emit("loop_rejected", name=call.name, count=seen[signature])
                plan.append(
                    (
                        call,
                        ToolResult(
                            f"You have already made this exact {call.name} call "
                            f"{seen[signature] - 1} times. Repeating it will not give a new "
                            "result. Try different arguments, use what you already have, or "
                            "finish.",
                            True,
                        ),
                    )
                )
                continue
            plan.append((call, None))

        pending = [call for call, res in plan if res is None]
        executed: dict[str, ToolResult] = {}
        if len(pending) == 1:
            executed[pending[0].id] = self._execute(pending[0])
        elif pending:
            with ThreadPoolExecutor(max_workers=min(len(pending), 8)) as pool:
                for call, result in zip(pending, pool.map(self._execute, pending), strict=True):
                    executed[call.id] = result

        results = [(call, res if res is not None else executed[call.id]) for call, res in plan]
        aborted = loop_rejections >= cfg.max_loop_rejections
        return results, loop_rejections, aborted

    def _execute(self, call: ToolCall) -> ToolResult:
        started = self._clock()
        result = self.tools.execute(call)
        self.tracer.emit(
            "tool_result",
            id=call.id,
            name=call.name,
            is_error=result.is_error,
            chars=len(result.content),
            truncated=bool(result.meta.get("truncated")),
            latency_s=round(self._clock() - started, 4),
            preview=result.content[:300],
        )
        return result

    def _trace_llm(self, step: int, response: LLMResponse, cost: float, latency: float) -> None:
        u = response.usage
        self.tracer.emit(
            "llm_call",
            step=step,
            model=response.model or self.llm.model,
            stop_reason=response.stop_reason,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_tokens,
            cache_write_tokens=u.cache_write_tokens,
            cost_usd=round(cost, 6),
            latency_s=round(latency, 3),
            request_id=response.request_id,
            tool_calls=[c.name for c in response.tool_calls],
            text=response.text[:500],
            thinking=response.thinking[:500],
        )
