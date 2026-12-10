import pytest

from dossier.llm import LLMError, ScriptedModel, Turn


def _call(model, messages=None):
    return model.complete(system="s", messages=messages or [], tools=[], max_tokens=10)


def test_tool_turn_has_tool_use_stop_reason_and_replayable_content():
    model = ScriptedModel([Turn(text="looking", tool_calls=[("search", {"q": "x"})])])
    response = _call(model)
    assert response.stop_reason == "tool_use"
    assert response.tool_calls[0].name == "search"
    kinds = [block["type"] for block in response.raw_content]
    assert kinds == ["text", "tool_use"]
    assert response.raw_content[1]["id"] == response.tool_calls[0].id


def test_plain_turn_ends():
    assert _call(ScriptedModel([Turn(text="done")])).stop_reason == "end_turn"


def test_callable_turns_see_the_request():
    seen = []

    def turn(request):
        seen.append(len(request.messages))
        return Turn(text="ok")

    _call(ScriptedModel([turn]), messages=[{"role": "user", "content": "hi"}])
    assert seen == [1]


def test_running_out_of_turns_is_an_error():
    model = ScriptedModel([Turn(text="a")])
    _call(model)
    with pytest.raises(LLMError):
        _call(model)
