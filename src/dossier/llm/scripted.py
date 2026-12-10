"""A deterministic model for tests, evals and the offline demo.

A script is a list of turns. Each turn is either a :class:`Turn` or a callable that
receives the request (so a test can assert on what the harness sent, or branch on the
tool results it has seen) and returns a :class:`Turn`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dossier.llm.base import LLMError
from dossier.types import LLMResponse, Message, StopReason, ToolCall, Usage


@dataclass
class Turn:
    text: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    stop_reason: StopReason | None = None
    usage: Usage = field(default_factory=lambda: Usage(input_tokens=1000, output_tokens=200))


@dataclass
class Request:
    system: str
    messages: list[Message]
    tools: list[dict[str, Any]]
    max_tokens: int


TurnSource = Turn | Callable[[Request], Turn]

_ids = itertools.count(1)


class ScriptedModel:
    def __init__(self, script: list[TurnSource], model: str = "claude-opus-5-5") -> None:
        self.model = model
        self._script = list(script)
        self._cursor = 0
        self.requests: list[Request] = []

    @property
    def calls(self) -> int:
        return len(self.requests)

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> LLMResponse:
        request = Request(system, list(messages), tools, max_tokens)
        self.requests.append(request)
        if self._cursor >= len(self._script):
            raise LLMError("scripted model ran out of turns")
        source = self._script[self._cursor]
        self._cursor += 1
        turn = source(request) if callable(source) else source

        calls = [ToolCall(f"toolu_{next(_ids):04d}", n, dict(i)) for n, i in turn.tool_calls]
        stop = turn.stop_reason or ("tool_use" if calls else "end_turn")
        raw: list[dict[str, Any]] = []
        if turn.text:
            raw.append({"type": "text", "text": turn.text})
        raw += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
        return LLMResponse(
            text=turn.text,
            tool_calls=calls,
            stop_reason=stop,
            usage=turn.usage,
            raw_content=raw,
            model=self.model,
            request_id=f"req_scripted_{self._cursor}",
        )
