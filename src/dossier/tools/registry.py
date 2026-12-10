"""Tool definitions and safe execution.

The registry is the only place tools are run. It guarantees that whatever a tool does,
the model gets a well-formed ``tool_result`` back:

* inputs are validated against the tool's JSON schema, and a bad call comes back as an
  error that says what was wrong, so the model can correct itself;
* exceptions never escape; they become ``is_error`` results;
* a slow tool is abandoned after its timeout;
* ``TransientToolError`` is retried with exponential backoff, anything else is not;
* oversized output is cut to a head and the full text goes to the artifact store.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from dossier.artifacts import ArtifactStore
from dossier.types import ToolCall, ToolResult


class ToolError(Exception):
    """Raise from a tool for a failure the model should read and react to."""


class TransientToolError(ToolError):
    """A failure worth retrying (timeouts, 5xx, rate limits)."""


ToolFn = Callable[[dict[str, Any]], "str | ToolResult"]


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: ToolFn
    timeout_s: float = 30.0
    max_retries: int = 2
    backoff_s: float = 0.5
    meta: dict[str, Any] = field(default_factory=dict)

    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolRegistry:
    def __init__(
        self,
        artifacts: ArtifactStore | None = None,
        max_result_chars: int = 8000,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.artifacts = artifacts or ArtifactStore()
        self.max_result_chars = max_result_chars
        self._sleep = sleep
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tool")

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def definitions(self) -> list[dict[str, Any]]:
        # Sorted so the tools block is byte-identical between requests (prompt caching).
        return [self._tools[name].definition() for name in self.names()]

    def execute(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(self.names())
            return ToolResult(f"Unknown tool {call.name!r}. Available tools: {known}.", True)

        try:
            jsonschema.validate(call.input, tool.input_schema)
        except jsonschema.ValidationError as exc:
            where = "/".join(str(p) for p in exc.absolute_path) or "input"
            return ToolResult(f"Invalid arguments for {call.name} at {where}: {exc.message}", True)

        result = self._run_with_retries(tool, call.input)
        return self._shrink(result)

    def _run_with_retries(self, tool: Tool, args: dict[str, Any]) -> ToolResult:
        attempt = 0
        while True:
            try:
                future = self._pool.submit(tool.fn, args)
                raw = future.result(timeout=tool.timeout_s)
                return raw if isinstance(raw, ToolResult) else ToolResult(str(raw))
            except FutureTimeout:
                # The worker thread cannot be killed; it is abandoned and its result dropped.
                return ToolResult(f"{tool.name} timed out after {tool.timeout_s:g}s.", True)
            except TransientToolError as exc:
                if attempt >= tool.max_retries:
                    msg = f"{tool.name} failed after {attempt + 1} attempts: {exc}"
                    return ToolResult(msg, True)
                self._sleep(tool.backoff_s * (2**attempt))
                attempt += 1
            except ToolError as exc:
                return ToolResult(f"{tool.name} error: {exc}", True)
            except Exception as exc:  # a tool bug must not crash the run
                return ToolResult(f"{tool.name} crashed: {type(exc).__name__}: {exc}", True)

    def _shrink(self, result: ToolResult) -> ToolResult:
        text = result.content
        if len(text) <= self.max_result_chars:
            return result
        artifact_id = self.artifacts.put(text)
        head = text[: self.max_result_chars]
        note = (
            f"\n\n[truncated: showing {len(head)} of {len(text)} characters. "
            f"Call read_artifact with id={artifact_id!r} and an offset to read more.]"
        )
        meta = {**result.meta, "truncated": True, "artifact_id": artifact_id}
        return ToolResult(head + note, result.is_error, meta)
