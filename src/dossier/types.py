"""Provider-neutral types shared by the harness, the model clients and the tracer.

The harness never touches SDK objects. Each model client converts its provider's
response into an :class:`LLMResponse`, and keeps the provider's original content in
``raw_content`` so it can be replayed verbatim on the next request (thinking blocks
must be passed back unchanged, so the harness treats history as append-only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "pause_turn", "other"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    usage: Usage
    raw_content: Any
    model: str = ""
    request_id: str | None = None
    refusal_category: str | None = None
    thinking: str = ""  # reasoning summary, for traces only; never fed back separately


@dataclass
class ToolResult:
    """What a tool hands back to the model."""

    content: str
    is_error: bool = False
    # Structured side data for the harness (never shown to the model).
    meta: dict[str, Any] = field(default_factory=dict)


Message = dict[str, Any]
