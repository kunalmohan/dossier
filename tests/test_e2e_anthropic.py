"""The full stack (harness, tools, real Anthropic SDK) against a local fake Messages API."""

import json

import anthropic
import pytest

from dossier.llm.anthropic_client import AnthropicModel
from dossier.research.session import run_research
from fake_api import FakeMessagesAPI, message

QUOTE = "Construction finished in March 1889."


def tool_use(id_, name, **input_):
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


@pytest.fixture
def conversation():
    thinking = {"type": "thinking", "thinking": "Search first.", "signature": "sig-1"}
    return [
        message(
            [thinking, tool_use("toolu_a", "web_search", query="Eiffel Tower")],
            "tool_use",
            cache_creation_input_tokens=500,
        ),
        message(
            [
                tool_use("toolu_b", "fetch_page", url="https://corpus.test/eiffel"),
                tool_use("toolu_c", "fetch_page", url="https://corpus.test/louvre"),
            ],
            "tool_use",
            cache_read_input_tokens=500,
        ),
        message(
            [
                tool_use(
                    "toolu_d",
                    "submit_report",
                    summary="Finished in 1889 [S1].",
                    findings=[{"claim": "Built 1889", "source_id": "S1", "quote": QUOTE}],
                    confidence="high",
                )
            ],
            "tool_use",
            cache_read_input_tokens=900,
        ),
    ]


def test_full_run_over_the_wire(conversation, corpus, tmp_path):
    with FakeMessagesAPI(conversation) as api:
        client = anthropic.Anthropic(base_url=api.url, api_key="test", max_retries=0)
        outcome = run_research(
            "When was the Eiffel Tower finished?",
            AnthropicModel(client=client),
            corpus,
            corpus,
            runs_dir=tmp_path,
            sleep=lambda _s: None,
        )

    assert outcome.result.status == "completed"
    assert outcome.report.verified_count == 1 and outcome.report.sources[0]["id"] == "S1"
    assert len(api.requests) == 3

    # Request 2 replays the assistant turn with its thinking block untouched...
    replayed = api.requests[1]["messages"][1]["content"]
    assert replayed[0] == {"type": "thinking", "thinking": "Search first.", "signature": "sig-1"}
    # ...and request 3 carries both parallel tool results in a single user message, in order.
    results = api.requests[2]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_b", "toolu_c"]
    assert all(r["type"] == "tool_result" for r in results)

    # History is append-only: each request's messages extend the previous request's.
    for earlier, later in zip(api.requests, api.requests[1:], strict=False):
        assert later["messages"][: len(earlier["messages"])] == earlier["messages"]

    # Static prefix: identical system prompt and tools block on every request.
    assert len({r["system"] for r in api.requests}) == 1
    assert len({json.dumps(r["tools"]) for r in api.requests}) == 1
    assert all(r["cache_control"] == {"type": "ephemeral"} for r in api.requests)


def test_cost_and_cache_accounting_reach_the_trace(conversation, corpus, tmp_path):
    with FakeMessagesAPI(conversation) as api:
        client = anthropic.Anthropic(base_url=api.url, api_key="test", max_retries=0)
        outcome = run_research(
            "q",
            AnthropicModel(client=client),
            corpus,
            corpus,
            runs_dir=tmp_path,
            sleep=lambda _s: None,
        )
    stats = outcome.result.stats
    assert stats["priced"] is True and stats["cost_usd"] > 0
    calls = [json.loads(line) for line in (outcome.run_dir / "trace.jsonl").open()]
    llm = [c for c in calls if c["type"] == "llm_call"]
    assert [c["cache_write_tokens"] for c in llm] == [500, 0, 0]
    assert [c["cache_read_tokens"] for c in llm] == [0, 500, 900]


def test_api_outage_mid_run_returns_a_partial_report(corpus, tmp_path):
    script = [
        message([tool_use("toolu_a", "take_note", text="Eiffel finished in 1889")], "tool_use"),
        500,
    ]
    with FakeMessagesAPI(script) as api:
        client = anthropic.Anthropic(base_url=api.url, api_key="test", max_retries=0)
        outcome = run_research(
            "q",
            AnthropicModel(client=client),
            corpus,
            corpus,
            runs_dir=tmp_path,
            sleep=lambda _s: None,
        )
    assert outcome.result.status == "error"
    assert outcome.report.status == "partial" and "1889" in outcome.report.summary
    assert (outcome.run_dir / "report.md").exists()
