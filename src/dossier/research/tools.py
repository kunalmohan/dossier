"""The research agent's tools, wired to one run's state."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from dossier.artifacts import ArtifactStore
from dossier.research.fetch import PageFetcher
from dossier.research.report import Finding, Report, cited_sources
from dossier.research.search import SearchBackend
from dossier.research.sources import SourceRegistry, verify_quote
from dossier.tools.registry import Tool, ToolError, ToolRegistry
from dossier.types import ToolResult

TERMINAL_TOOL = "submit_report"
MAX_SUBMIT_REJECTIONS = 2


@dataclass
class ResearchState:
    question: str
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    notes: list[str] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)
    report: Report | None = None
    submit_rejections: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)


def build_registry(
    state: ResearchState,
    search: SearchBackend,
    fetcher: PageFetcher,
    *,
    artifacts: ArtifactStore | None = None,
    max_result_chars: int = 8000,
    **registry_kwargs: Any,
) -> ToolRegistry:
    registry = ToolRegistry(
        artifacts=artifacts, max_result_chars=max_result_chars, **registry_kwargs
    )

    # ---------------------------------------------------------------- web_search
    def web_search(args: dict[str, Any]) -> str:
        query = args["query"].strip()
        with state._lock:
            state.searches.append(query)
        results = search.search(query, args.get("limit", 5))
        if not results:
            return "No results. Try different or fewer keywords."
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r.title}\n   {r.url}\n   {r.snippet}")
        lines.append("\nSnippets are not sources: call fetch_page to read a page before citing it.")
        return "\n".join(lines)

    registry.register(
        Tool(
            "web_search",
            f"Search ({search.name}) for pages relevant to a query. Returns titles, URLs and "
            "short snippets. Use specific keywords rather than full questions.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            web_search,
            timeout_s=30,
        )
    )

    # ---------------------------------------------------------------- fetch_page
    def fetch_page(args: dict[str, Any]) -> str:
        page = fetcher.fetch(args["url"].strip())
        source = state.sources.add(page.url, page.title, page.text)
        return f"[{source.id}] {source.title}\nURL: {source.url}\n\n{source.text}"

    registry.register(
        Tool(
            "fetch_page",
            "Fetch a web page and read its text. Each page you fetch gets a source id like S1, "
            "which is what you cite in your report. Long pages are cut off: use read_artifact "
            "to read the rest.",
            {
                "type": "object",
                "properties": {"url": {"type": "string", "format": "uri"}},
                "required": ["url"],
                "additionalProperties": False,
            },
            fetch_page,
            timeout_s=45,
        )
    )

    # ------------------------------------------------------------ read_artifact
    def read_artifact(args: dict[str, Any]) -> str:
        offset = args.get("offset", 0)
        # Leave room for the trailer so this result is never itself truncated again.
        page = max(200, max_result_chars - 200)
        chunk = registry.artifacts.get(args["id"], offset, page)
        if chunk is None:
            raise ToolError(f"no artifact {args['id']!r}")
        total = registry.artifacts.size(args["id"]) or 0
        end = offset + len(chunk)
        tail = f"\n\n[characters {offset}-{end} of {total}]" + (
            f" Next offset: {end}." if end < total else " End of text."
        )
        return chunk + tail

    registry.register(
        Tool(
            "read_artifact",
            "Read more of a long tool result that was truncated. Pass the artifact id from the "
            "truncation notice and a character offset.",
            {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
            read_artifact,
        )
    )

    # ---------------------------------------------------------------- take_note
    def take_note(args: dict[str, Any]) -> str:
        with state._lock:
            state.notes.append(args["text"].strip())
            return f"Noted ({len(state.notes)} notes saved)."

    registry.register(
        Tool(
            "take_note",
            "Save a short note on a fact, a lead to follow up, or a conflict between sources. "
            "Notes survive if the run is cut short and are used to build a partial report.",
            {
                "type": "object",
                "properties": {"text": {"type": "string", "minLength": 3, "maxLength": 1000}},
                "required": ["text"],
                "additionalProperties": False,
            },
            take_note,
        )
    )

    # ------------------------------------------------------------ submit_report
    def submit_report(args: dict[str, Any]) -> ToolResult:
        findings = []
        problems = []
        for i, raw in enumerate(args["findings"], 1):
            verdict = verify_quote(state.sources, raw["source_id"], raw["quote"])
            findings.append(
                Finding(
                    raw["claim"].strip(),
                    raw["source_id"].strip().upper(),
                    raw["quote"].strip(),
                    verdict.ok,
                    verdict.reason,
                )
            )
            if not verdict.ok:
                problems.append(f"finding {i}: {verdict.reason}")

        with state._lock:
            if problems and state.submit_rejections < MAX_SUBMIT_REJECTIONS:
                state.submit_rejections += 1
                left = MAX_SUBMIT_REJECTIONS - state.submit_rejections
                return ToolResult(
                    "Report NOT accepted. Every finding needs a quote copied verbatim from a "
                    "page you fetched.\n- "
                    + "\n- ".join(problems)
                    + "\nFix these (re-fetch the page if you need its exact wording, or drop "
                    f"the finding) and call submit_report again. {left} attempt(s) left "
                    "before unverified findings are published with a warning.",
                    is_error=True,
                )
            report = Report(
                question=state.question,
                summary=args["summary"].strip(),
                findings=findings,
                confidence=args.get("confidence", "medium"),
                limitations=args.get("limitations", "").strip(),
                sources=cited_sources(findings, state.sources),
            )
            state.report = report
        unverified = len(findings) - report.verified_count
        suffix = f" {unverified} finding(s) are flagged as unverified." if unverified else ""
        return ToolResult(
            f"Report accepted.{suffix}", meta={"terminal": True, "report": report.to_dict()}
        )

    registry.register(
        Tool(
            TERMINAL_TOOL,
            "Finish the task by submitting the final answer. Each finding is one claim with the "
            "id of the fetched source and a short quote copied verbatim from that page. The "
            "harness checks every quote against the page text.",
            {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "The answer, in a few paragraphs at most. "
                        "Cite sources inline like [S1].",
                    },
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "claim": {"type": "string"},
                                "source_id": {"type": "string", "pattern": "^[Ss][0-9]+$"},
                                "quote": {
                                    "type": "string",
                                    "description": "Verbatim excerpt, 20-500 characters.",
                                },
                            },
                            "required": ["claim", "source_id", "quote"],
                            "additionalProperties": False,
                        },
                    },
                    "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    "limitations": {
                        "type": "string",
                        "description": "What could not be found, conflicts, or caveats.",
                    },
                },
                "required": ["summary", "findings", "confidence"],
                "additionalProperties": False,
            },
            submit_report,
        )
    )
    return registry


def salvage_report(state: ResearchState, reason: str) -> Report:
    """Build a partial report without the model, from what the run collected."""
    if state.notes:
        body = "Notes collected before the run stopped:\n\n" + "\n".join(
            f"- {n}" for n in state.notes
        )
    else:
        body = "The run stopped before any conclusions were recorded."
    return Report(
        question=state.question,
        summary=body,
        findings=[],
        confidence="low",
        limitations="The agent did not finish; treat the notes as unverified leads.",
        sources=[s.public() for s in state.sources.all()],
        status="partial",
        note=f"Run stopped early: {reason}.",
    )
