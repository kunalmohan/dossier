"""Claude via the official Anthropic SDK (Messages API, manual tool loop).

Request choices, and why:

* ``thinking: adaptive`` and an explicit ``effort``: the model decides how much to think,
  and effort is the one lever for depth versus cost (it defaults lower than most people
  expect on the newest models, so it is always set).
* top-level ``cache_control``: in an agent loop each request repeats the whole prefix
  (tools, system prompt, history), so automatic prompt caching is the biggest free win.
  Tool definitions are sorted by name and the system prompt is static, so the prefix is
  byte-stable between turns.
* no forced ``tool_choice`` and no sampling parameters: the newest models reject both.
* ``response.content`` is handed back untouched as ``raw_content`` so thinking blocks
  are replayed exactly as received.
* the SDK already retries 429/5xx/connection errors with backoff (``max_retries``), so
  there is no retry loop here. What is left after that becomes an :class:`LLMError`.
"""

from __future__ import annotations

from typing import Any

import anthropic

from dossier.llm.base import LLMError
from dossier.types import LLMResponse, Message, StopReason, ToolCall, Usage

DEFAULT_MODEL = "claude-opus-5-5"

_STOP: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "pause_turn": "pause_turn",
}


class AnthropicModel:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str = "high",
        thinking: bool = True,
        max_retries: int = 4,
        timeout: float = 300.0,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.thinking = thinking
        self._client = client or anthropic.Anthropic(max_retries=max_retries, timeout=timeout)

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> LLMResponse:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "tools": tools,
            "cache_control": {"type": "ephemeral"},
            "output_config": {"effort": self.effort},
        }
        if self.thinking:
            params["thinking"] = {"type": "adaptive", "display": "summarized"}
        try:
            response = self._client.messages.create(**params)
        except anthropic.AuthenticationError as exc:
            raise LLMError(
                "authentication failed: run `ant auth login` or set ANTHROPIC_API_KEY"
            ) from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"request rejected: {exc.message}") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError(f"permission denied: {exc.message}") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"model or endpoint not found: {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("rate limited after retries; try again later") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"network error: {exc}") from exc
        except anthropic.AnthropicError as exc:
            raise LLMError(f"Anthropic SDK error: {exc}") from exc
        except TypeError as exc:
            # The SDK reports "no credentials" as a TypeError when it builds the request.
            if "authentication method" not in str(exc):
                raise
            raise LLMError(
                "no credentials found: run `ant auth login` or set ANTHROPIC_API_KEY"
            ) from exc
        return self._convert(response)

    def _convert(self, response: Any) -> LLMResponse:
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                if block.thinking:
                    thinking_parts.append(block.thinking)
            elif block.type == "tool_use":
                calls.append(ToolCall(block.id, block.name, dict(block.input)))

        u = response.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        stop = _STOP.get(response.stop_reason or "", "other")
        details = getattr(response, "stop_details", None)
        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=calls,
            stop_reason=stop,
            usage=usage,
            raw_content=response.content,
            model=response.model,
            request_id=getattr(response, "_request_id", None),
            refusal_category=getattr(details, "category", None) if details else None,
            thinking="\n".join(thinking_parts).strip(),
        )
