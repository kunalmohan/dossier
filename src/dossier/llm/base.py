"""The one interface the harness needs from a model."""

from __future__ import annotations

from typing import Any, Protocol

from dossier.types import LLMResponse, Message


class LLMError(Exception):
    """A model call failed in a way the harness should record and stop on."""


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> LLMResponse:
        """Run one model turn.

        ``tools`` are plain Anthropic-style tool definitions
        (``name`` / ``description`` / ``input_schema``). The returned
        ``raw_content`` is appended to history unchanged by the harness.
        """
        ...
