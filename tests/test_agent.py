import threading
import time

import pytest

from dossier.agent import Agent, AgentConfig
from dossier.budget import Budget
from dossier.llm import LLMError, ScriptedModel, Turn
from dossier.tools.registry import Tool, ToolRegistry
from dossier.tracing import Tracer
from dossier.types import ToolResult, Usage

SCHEMA = {
    "type": "object",
    "properties": {"q": {"type": "string"}},
    "required": ["q"],
    "additionalProperties": False,
}


def registry(**extra):
    reg = ToolRegistry(sleep=lambda _s: None)
    reg.register(Tool("echo", "echo", SCHEMA, lambda a: f"echo:{a['q']}"))
    reg.register(
        Tool(
            "submit",
            "finish",
            SCHEMA,
            lambda a: ToolResult(f"final:{a['q']}", meta={"terminal": True}),
        )
    )
    for name, fn in extra.items():
        reg.register(Tool(name, name, SCHEMA, fn))
    return reg


def agent(script, reg=None, **cfg):
    model = ScriptedModel(script)
    terminal = cfg.pop("terminal_tool", "submit")
    config = AgentConfig(system_prompt="sys", terminal_tool=terminal, **cfg)
    tracer = Tracer()
    return Agent(model, reg or registry(), config, tracer), model, tracer


def test_tool_call_then_terminal_tool_completes():
    a, model, _ = agent(
        [
            Turn(tool_calls=[("echo", {"q": "a"})]),
            Turn(tool_calls=[("submit", {"q": "done"})]),
        ]
    )
    result = a.run("task")
    assert result.status == "completed"
    assert result.final_text == "final:done"
    assert model.calls == 2


def test_every_tool_use_gets_a_result_in_one_message_in_order():
    a, model, _ = agent(
        [
            Turn(tool_calls=[("echo", {"q": "1"}), ("echo", {"q": "2"}), ("nope", {})]),
            Turn(tool_calls=[("submit", {"q": "x"})]),
        ]
    )
    a.run("task")
    second = model.requests[1].messages
    assistant, user = second[1], second[2]
    ids = [b["id"] for b in assistant["content"] if b["type"] == "tool_use"]
    results = [b for b in user["content"] if b["type"] == "tool_result"]
    assert [r["tool_use_id"] for r in results] == ids
    assert results[0]["content"] == "echo:1"
    assert results[2]["is_error"] is True  # unknown tool still answered


def test_history_is_append_only_and_raw_content_is_replayed_verbatim():
    a, model, _ = agent(
        [Turn(tool_calls=[("echo", {"q": "a"})]), Turn(tool_calls=[("submit", {"q": "d"})])]
    )
    result = a.run("task")
    first_request = model.requests[0].messages
    final = result.messages
    # The first request was a prefix of what the last request saw.
    assert final[: len(first_request)] == first_request
    assert final[1]["content"][0]["type"] == "tool_use"


def test_parallel_tool_calls_run_concurrently():
    barrier = threading.Barrier(2, timeout=2)

    def meet(args):
        barrier.wait()
        return "met"

    reg = registry(meet=meet)
    a, _, _ = agent(
        [
            Turn(tool_calls=[("meet", {"q": "1"}), ("meet", {"q": "2"})]),
            Turn(tool_calls=[("submit", {"q": "x"})]),
        ],
        reg,
    )
    started = time.monotonic()
    assert a.run("t").status == "completed"
    assert time.monotonic() - started < 2  # would deadlock/timeout if sequential


def test_model_that_stops_without_terminal_tool_is_nudged_then_accepted():
    a, model, tracer = agent(
        [Turn(text="here is my answer"), Turn(text="still prose"), Turn(text="prose again")],
        max_finish_nudges=2,
    )
    result = a.run("t")
    assert result.status == "completed" and result.final_text == "prose again"
    assert [e.data["reason"] for e in tracer.of_type("nudge")] == ["missing_terminal_tool"] * 2


def test_nudge_leads_to_real_submission():
    a, _, _ = agent([Turn(text="prose"), Turn(tool_calls=[("submit", {"q": "ok"})])])
    assert a.run("t").final_text == "final:ok"


def test_no_terminal_tool_configured_ends_on_plain_answer():
    a, _, _ = agent([Turn(text="42")], terminal_tool=None)
    result = a.run("t")
    assert result.status == "completed" and result.final_text == "42"


def test_step_budget_stops_the_run():
    script = [Turn(tool_calls=[("echo", {"q": str(i)})]) for i in range(10)]
    a, model, _ = agent(script, budget=Budget(max_steps=3))
    result = a.run("t")
    assert result.status == "budget_exhausted" and "steps" in result.detail
    assert model.calls == 3


def test_cost_budget_stops_the_run():
    pricey = Usage(output_tokens=200_000)  # $4 on opus 5.5
    script = [Turn(tool_calls=[("echo", {"q": str(i)})], usage=pricey) for i in range(5)]
    a, model, _ = agent(script, budget=Budget(max_cost_usd=1.0))
    assert a.run("t").detail.startswith("cost")
    assert model.calls == 1


def test_budget_warning_is_injected_into_the_tool_result_message():
    script = [Turn(tool_calls=[("echo", {"q": str(i)})]) for i in range(5)]
    script.append(Turn(tool_calls=[("submit", {"q": "x"})]))
    a, model, tracer = agent(script, budget=Budget(max_steps=10, warn_at=0.5))
    a.run("t")
    assert len(tracer.of_type("budget_warning")) == 1
    texts = [
        b["text"]
        for m in model.requests[-1].messages
        if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"]
        if b["type"] == "text"
    ]
    assert len(texts) == 1 and "Budget notice" in texts[0]


def test_repeated_identical_calls_are_refused_then_run_aborts():
    same = [Turn(tool_calls=[("echo", {"q": "same"})]) for _ in range(12)]
    a, _, tracer = agent(same, repeat_limit=2, max_loop_rejections=3)
    result = a.run("t")
    assert result.status == "loop_detected"
    assert len(tracer.of_type("loop_rejected")) == 3


def test_a_single_repeat_is_refused_but_the_run_can_recover():
    script = [
        Turn(tool_calls=[("echo", {"q": "same"})]),
        Turn(tool_calls=[("echo", {"q": "same"})]),
        Turn(tool_calls=[("submit", {"q": "ok"})]),
    ]
    a, model, _ = agent(script, repeat_limit=1)
    result = a.run("t")
    assert result.status == "completed"
    refused = model.requests[2].messages[-1]["content"][0]
    assert refused["is_error"] and "already made this exact" in refused["content"]


def test_model_error_returns_partial_result_not_exception():
    def boom(_request):
        raise LLMError("overloaded")

    a, _, _ = agent([Turn(text="x", tool_calls=[("echo", {"q": "a"})]), boom])
    result = a.run("t")
    assert result.status == "error" and "overloaded" in result.detail
    assert result.final_text == "x"


def test_refusal_ends_the_run():
    a, _, _ = agent([Turn(stop_reason="refusal")])
    assert a.run("t").status == "refused"


def test_max_tokens_with_tool_call_answers_it_with_an_error():
    script = [
        Turn(tool_calls=[("echo", {"q": "a"})], stop_reason="max_tokens"),
        Turn(tool_calls=[("submit", {"q": "ok"})]),
    ]
    a, model, _ = agent(script)
    a.run("t")
    answer = model.requests[1].messages[-1]["content"][0]
    assert answer["is_error"] and "cut off" in answer["content"]


def test_max_tokens_without_tool_call_asks_to_continue():
    script = [Turn(text="partial", stop_reason="max_tokens"), Turn(text="done")]
    a, model, _ = agent(script, terminal_tool=None)
    assert a.run("t").final_text == "done"
    assert "cut off" in model.requests[1].messages[-1]["content"]


def test_context_limit_stops_the_run():
    big = Usage(input_tokens=200_000)
    script = [Turn(tool_calls=[("echo", {"q": "a"})], usage=big)]
    a, _, _ = agent(script, max_context_tokens=100_000)
    assert a.run("t").status == "context_full"


def test_trace_records_the_run():
    a, _, tracer = agent(
        [Turn(tool_calls=[("echo", {"q": "a"})]), Turn(tool_calls=[("submit", {"q": "x"})])]
    )
    a.run("t")
    kinds = [e.type for e in tracer.events]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end"
    assert kinds.count("llm_call") == 2 and kinds.count("tool_result") == 2
    assert tracer.of_type("run_end")[0].data["steps"] == 2


@pytest.mark.parametrize("n", [1, 3])
def test_tool_calls_are_counted(n):
    calls = [("echo", {"q": str(i)}) for i in range(n)]
    a, _, tracer = agent([Turn(tool_calls=calls), Turn(tool_calls=[("submit", {"q": "x"})])])
    a.run("t")
    assert tracer.of_type("run_end")[0].data["tool_calls"] == n + 1
