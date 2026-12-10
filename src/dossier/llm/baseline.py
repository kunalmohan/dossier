"""A deterministic, non-LLM "agent policy" that speaks the same interface as a model.

It searches the question, reads the top pages, and quotes the sentences that share the
most words with the question. There is no reasoning in it, which is the point:

* the offline demo and the CI evals can drive the *whole* harness (tools, budgets,
  tracing, citation checks) with no API key and fully reproducible results;
* it is the floor in the eval suite. A real model has to beat it, and the cases it fails
  (multi-hop questions, false premises) show what the model adds.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

from dossier.llm.scripted import _ids
from dossier.research.search import _tokens
from dossier.types import LLMResponse, Message, ToolCall, Usage

_URL = re.compile(r"^\s+(https?://\S+)\s*$", re.MULTILINE)
_PAGE = re.compile(r"\[(S\d+)\] (.*?)\nURL: (\S+)\n\n(.*)", re.DOTALL)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_counter = itertools.count()


def _stem(token: str) -> str:
    """Crude suffix stripping so "landed" matches "land" and "lasted" matches "last"."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _stems(text: str) -> set[str]:
    return {_stem(t) for t in _tokens(text)}


def _block_text(block: dict[str, Any]) -> str:
    content = block.get("content", "")
    return content if isinstance(content, str) else " ".join(map(str, content))


class ExtractiveBaseline:
    model = "baseline-extractive"

    def __init__(self, fetch_top: int = 2, sentences: int = 2) -> None:
        self.fetch_top = fetch_top
        self.sentences = sentences

    # ------------------------------------------------------------------- policy

    def complete(
        self, *, system: str, messages: list[Message], tools: list[dict], max_tokens: int
    ) -> LLMResponse:
        question = messages[0]["content"]
        calls: list[tuple[str, dict[str, Any]]]
        last = messages[-1]
        if len(messages) == 1:
            calls = [("web_search", {"query": question})]
        else:
            names = [b["name"] for b in messages[-2]["content"] if b["type"] == "tool_use"]
            results = [b for b in last["content"] if b["type"] == "tool_result"]
            if names and names[0] == "web_search":
                urls = _URL.findall(_block_text(results[0]))[: self.fetch_top]
                calls = (
                    [("fetch_page", {"url": u}) for u in urls]
                    if urls
                    else [("submit_report", self._abstain("The search returned no results."))]
                )
            elif names and names[0] == "fetch_page":
                calls = [("submit_report", self._report(question, results))]
            else:  # a report was rejected or something unexpected: stop
                return self._response("", [])
        return self._response("", calls, messages)

    # ---------------------------------------------------------------- reporting

    def _abstain(self, why: str) -> dict[str, Any]:
        return {
            "summary": "I could not find an answer to this question.",
            "findings": [],
            "confidence": "low",
            "limitations": why,
        }

    def _report(self, question: str, results: list[dict[str, Any]]) -> dict[str, Any]:
        terms = _stems(question)
        scored: list[tuple[int, int, str, str]] = []
        for result in results:
            if result.get("is_error"):
                continue
            match = _PAGE.match(_block_text(result))
            if not match:
                continue
            source_id, _title, _url, text = match.groups()
            for order, sentence in enumerate(_SENTENCE.split(text.replace("\n", " "))):
                sentence = sentence.strip()
                if 20 <= len(sentence) <= 500:
                    overlap = len(terms & _stems(sentence))
                    scored.append((overlap, -order, source_id, sentence))
        scored.sort(reverse=True)
        picked = [s for s in scored[: self.sentences] if s[0] >= 2]
        if not picked:
            return self._abstain("No page contained text that clearly matched the question.")
        findings = [{"claim": s[3], "source_id": s[2], "quote": s[3]} for s in picked]
        summary = " ".join(f"{s[3]} [{s[2]}]" for s in picked)
        return {
            "summary": summary,
            "findings": findings,
            "confidence": "medium",
            "limitations": "Extractive baseline: quotes the best-matching sentences, no reasoning.",
        }

    # ------------------------------------------------------------------- output

    def _response(
        self,
        text: str,
        calls: list[tuple[str, dict[str, Any]]],
        messages: list[Message] | None = None,
    ) -> LLMResponse:
        tool_calls = [ToolCall(f"toolu_b{next(_ids):04d}", n, i) for n, i in calls]
        raw = [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in tool_calls
        ]
        size = sum(len(str(m["content"])) for m in messages or [])
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason="tool_use" if tool_calls else "end_turn",
            usage=Usage(input_tokens=size // 4, output_tokens=60),
            raw_content=raw,
            model=self.model,
            request_id=f"req_baseline_{next(_counter)}",
        )
