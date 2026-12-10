from dossier.research.report import render_markdown
from dossier.research.tools import MAX_SUBMIT_REJECTIONS, ResearchState, salvage_report
from dossier.types import ToolCall


def run(registry, name, **args):
    return registry.execute(ToolCall("id", name, args))


def test_web_search_lists_results_with_urls(research):
    _, registry = research
    result = run(registry, "web_search", query="Eiffel Tower height")
    assert "https://corpus.test/eiffel" in result.content
    assert "fetch_page" in result.content  # reminds the model snippets are not sources


def test_web_search_without_hits_gives_a_hint(research):
    _, registry = research
    assert "No results" in run(registry, "web_search", query="quantum chromodynamics").content


def test_search_queries_are_recorded(research):
    state, registry = research
    run(registry, "web_search", query="eiffel")
    assert state.searches == ["eiffel"]


def test_fetch_page_assigns_a_source_id_and_dedupes(research):
    state, registry = research
    first = run(registry, "fetch_page", url="https://corpus.test/eiffel")
    again = run(registry, "fetch_page", url="https://corpus.test/eiffel")
    assert first.content.startswith("[S1] Eiffel Tower")
    assert again.content.startswith("[S1]")
    assert len(state.sources) == 1


def test_fetch_page_failure_is_an_error_result(research):
    _, registry = research
    result = run(registry, "fetch_page", url="https://corpus.test/missing")
    assert result.is_error and "404" in result.content


def test_long_pages_are_truncated_but_fully_citable_and_pageable(research):
    state, registry = research
    result = run(registry, "fetch_page", url="https://corpus.test/long")
    assert result.meta["truncated"]
    # The *full* text is in the source registry even though the model saw a head.
    assert "Sentence number 599" in state.sources.get("S1").text
    page = run(registry, "read_artifact", id=result.meta["artifact_id"], offset=1000)
    assert "Next offset: 1800" in page.content and not page.meta.get("truncated")


def test_read_artifact_unknown_id(research):
    _, registry = research
    assert run(registry, "read_artifact", id="art_99").is_error


def test_take_note(research):
    state, registry = research
    assert "1 notes" in run(registry, "take_note", text="Eiffel is 330m").content
    assert state.notes == ["Eiffel is 330m"]


def good_report(**over):
    report = {
        "summary": "It is 330 metres tall [S1].",
        "findings": [
            {
                "claim": "Height is 330 m",
                "source_id": "S1",
                "quote": "It is 330 metres tall including antennas.",
            }
        ],
        "confidence": "high",
    }
    report.update(over)
    return report


def test_submit_report_accepts_verified_findings(research):
    state, registry = research
    run(registry, "fetch_page", url="https://corpus.test/eiffel")
    result = run(registry, "submit_report", **good_report())
    assert not result.is_error and result.meta["terminal"]
    assert state.report.verified_count == 1
    assert state.report.sources[0]["url"] == "https://corpus.test/eiffel"


def test_submit_report_rejects_a_fabricated_quote_with_actionable_feedback(research):
    state, registry = research
    run(registry, "fetch_page", url="https://corpus.test/eiffel")
    bad = good_report(
        findings=[
            {
                "claim": "Height is 400 m",
                "source_id": "S1",
                "quote": "The tower stands exactly four hundred metres high.",
            }
        ]
    )
    result = run(registry, "submit_report", **bad)
    assert result.is_error and "not found verbatim" in result.content
    assert "2 attempt(s) left" in result.content or "1 attempt(s) left" in result.content
    assert state.report is None


def test_citing_a_source_that_was_never_fetched_is_rejected(research):
    _, registry = research
    result = run(registry, "submit_report", **good_report())  # nothing fetched yet
    assert result.is_error and "unknown source" in result.content


def test_after_repeated_rejections_unverified_findings_are_published_with_a_flag(research):
    state, registry = research
    run(registry, "fetch_page", url="https://corpus.test/eiffel")
    bad = good_report(
        findings=[{"claim": "x", "source_id": "S1", "quote": "this was never in the page at all"}]
    )
    for _ in range(MAX_SUBMIT_REJECTIONS):
        assert run(registry, "submit_report", **bad).is_error
    final = run(registry, "submit_report", **bad)
    assert not final.is_error and "unverified" in final.content
    assert state.report.verified_count == 0
    assert "quote could not be verified" in render_markdown(state.report)


def test_malformed_source_id_fails_schema_validation(research):
    _, registry = research
    findings = [{"claim": "c", "source_id": "eiffel", "quote": "q" * 30}]
    assert (
        "Invalid arguments"
        in run(registry, "submit_report", **good_report(findings=findings)).content
    )


def test_an_honest_empty_report_is_allowed(research):
    _, registry = research
    result = run(
        registry,
        "submit_report",
        summary="I could not find this.",
        findings=[],
        confidence="low",
        limitations="No sources discussed it.",
    )
    assert not result.is_error


def test_salvage_report_uses_notes_and_sources():
    state = ResearchState(question="q")
    state.notes.append("Eiffel is 330 m")
    state.sources.add("https://a", "A", "text")
    report = salvage_report(state, "budget exhausted")
    assert report.status == "partial" and "330 m" in report.summary
    assert report.sources[0]["id"] == "S1"
    assert "Partial result" in render_markdown(report)
