import time

from dossier.tools.registry import Tool, ToolError, ToolRegistry, TransientToolError
from dossier.types import ToolCall

SCHEMA = {
    "type": "object",
    "properties": {"q": {"type": "string"}},
    "required": ["q"],
    "additionalProperties": False,
}


def make(fn, **kw):
    registry = ToolRegistry(sleep=lambda _s: None, **kw.pop("registry", {}))
    registry.register(Tool("t", "a tool", SCHEMA, fn, **kw))
    return registry


def call(registry, args):
    return registry.execute(ToolCall("id1", "t", args))


def test_success_returns_text():
    assert call(make(lambda a: f"hi {a['q']}"), {"q": "x"}).content == "hi x"


def test_unknown_tool_lists_alternatives():
    result = ToolRegistry().execute(ToolCall("i", "nope", {}))
    assert result.is_error and "Unknown tool" in result.content


def test_schema_violation_explains_the_problem():
    result = call(make(lambda a: "ok"), {"q": 5})
    assert result.is_error
    assert "q" in result.content and "Invalid arguments" in result.content


def test_missing_required_field():
    result = call(make(lambda a: "ok"), {})
    assert result.is_error and "required" in result.content


def test_exception_becomes_error_result():
    def boom(_):
        raise RuntimeError("kaput")

    result = call(make(boom), {"q": "x"})
    assert result.is_error and "RuntimeError" in result.content


def test_tool_error_is_not_retried():
    attempts = []

    def fn(_):
        attempts.append(1)
        raise ToolError("bad input")

    result = call(make(fn), {"q": "x"})
    assert result.is_error and len(attempts) == 1


def test_transient_error_is_retried_then_succeeds():
    attempts = []

    def fn(_):
        attempts.append(1)
        if len(attempts) < 3:
            raise TransientToolError("503")
        return "fine"

    result = call(make(fn, max_retries=2), {"q": "x"})
    assert result.content == "fine" and len(attempts) == 3


def test_transient_error_gives_up():
    def fn(_):
        raise TransientToolError("503")

    result = call(make(fn, max_retries=1), {"q": "x"})
    assert result.is_error and "2 attempts" in result.content


def test_timeout_is_reported():
    result = call(make(lambda a: time.sleep(0.5), timeout_s=0.05), {"q": "x"})
    assert result.is_error and "timed out" in result.content


def test_large_output_is_truncated_and_stored():
    registry = make(lambda a: "x" * 500, registry={"max_result_chars": 100})
    result = call(registry, {"q": "x"})
    assert result.meta["truncated"] and "read_artifact" in result.content
    assert registry.artifacts.get(result.meta["artifact_id"], 0, 1000) == "x" * 500


def test_definitions_are_sorted_for_cache_stability():
    registry = ToolRegistry()
    for name in ("b", "a", "c"):
        registry.register(Tool(name, "d", SCHEMA, lambda a: ""))
    assert [d["name"] for d in registry.definitions()] == ["a", "b", "c"]
