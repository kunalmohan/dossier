"""Hard limits for a run.

An agent loop with no ceiling is a bill waiting to happen, so every run carries a
:class:`Budget` and a :class:`BudgetTracker` that the loop consults before each model
call. Hitting a limit is a normal outcome, not an exception: the harness stops cleanly
and still returns whatever the agent has found so far.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from dossier.types import Usage


@dataclass(frozen=True)
class Budget:
    max_steps: int = 25  # model calls
    max_tool_calls: int = 60
    max_total_tokens: int = 600_000
    max_cost_usd: float = 2.00
    max_seconds: float = 600.0
    warn_at: float = 0.8  # fraction of any limit that triggers a "wrap up" nudge


@dataclass(frozen=True)
class Exhausted:
    limit: str
    detail: str


class BudgetTracker:
    def __init__(self, budget: Budget, clock: Callable[[], float] = time.monotonic) -> None:
        self.budget = budget
        self._clock = clock
        self._started = clock()
        self.steps = 0
        self.tool_calls = 0
        self.usage = Usage()
        self.cost_usd = 0.0
        self._warned = False

    @property
    def elapsed(self) -> float:
        return self._clock() - self._started

    def record_step(self, usage: Usage, cost_usd: float) -> None:
        self.steps += 1
        self.usage = self.usage + usage
        self.cost_usd += cost_usd

    def record_tool_calls(self, n: int) -> None:
        self.tool_calls += n

    def _ratios(self) -> dict[str, float]:
        b = self.budget
        return {
            "steps": self.steps / b.max_steps,
            "tool_calls": self.tool_calls / b.max_tool_calls,
            "tokens": self.usage.total_tokens / b.max_total_tokens,
            "cost": self.cost_usd / b.max_cost_usd,
            "time": self.elapsed / b.max_seconds,
        }

    def exhausted(self) -> Exhausted | None:
        b = self.budget
        checks = [
            ("steps", self.steps >= b.max_steps, f"{self.steps}/{b.max_steps} model calls"),
            (
                "tool_calls",
                self.tool_calls >= b.max_tool_calls,
                f"{self.tool_calls}/{b.max_tool_calls} tool calls",
            ),
            (
                "tokens",
                self.usage.total_tokens >= b.max_total_tokens,
                f"{self.usage.total_tokens}/{b.max_total_tokens} tokens",
            ),
            (
                "cost",
                self.cost_usd >= b.max_cost_usd,
                f"${self.cost_usd:.2f}/${b.max_cost_usd:.2f}",
            ),
            (
                "time",
                self.elapsed >= b.max_seconds,
                f"{self.elapsed:.0f}s/{b.max_seconds:.0f}s",
            ),
        ]
        for name, hit, detail in checks:
            if hit:
                return Exhausted(name, detail)
        return None

    def should_warn(self) -> str | None:
        """Once per run: a description of the most-used limit if it crossed ``warn_at``."""
        if self._warned:
            return None
        name, ratio = max(self._ratios().items(), key=lambda kv: kv[1])
        if ratio >= self.budget.warn_at:
            self._warned = True
            return f"{name} at {ratio:.0%} of its limit"
        return None

    def snapshot(self) -> dict[str, float | int]:
        return {
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "tokens": self.usage.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "elapsed_s": round(self.elapsed, 3),
        }
