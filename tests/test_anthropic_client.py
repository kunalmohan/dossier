import anthropic
import pytest

from dossier.llm import LLMError
from dossier.llm.anthropic_client import AnthropicModel
from fake_api import FakeMessagesAPI, message

TOOLS = [{"name": "a", "description": "d", "input_schema": {"type": "object", "properties": {}}}]


def model_for(api, **kw):
    client = anthropic.Anthropic(base_url=api.url, api_key="test", max_retries=0)
    return AnthropicModel(client=client, **kw)


def complete(model, messages=None):
    return model.complete(
        system="sys",
        messages=messages or [{"role": "user", "content": "hi"}],
        tools=TOOLS,
        max_tokens=1000,
    )


def test_request_shape():
    with FakeMessagesAPI([message([{"type": "text", "text": "hello"}])]) as api:
        complete(model_for(api, effort="medium"))
    body = api.requests[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "medium"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["tools"][0]["name"] == "a"
    for banned in ("temperature", "top_p", "top_k", "tool_choice"):
        assert banned not in body


def test_text_tool_calls_usage_and_thinking_are_parsed():
    content = [
        {"type": "thinking", "thinking": "plan it", "signature": "sig"},
        {"type": "text", "text": "searching"},
        {"type": "tool_use", "id": "toolu_1", "name": "a", "input": {"q": "x"}},
    ]
    reply = message(content, "tool_use", cache_read_input_tokens=50, cache_creation_input_tokens=7)
    with FakeMessagesAPI([reply]) as api:
        response = complete(model_for(api))
    assert response.stop_reason == "tool_use"
    assert response.text == "searching" and response.thinking == "plan it"
    assert response.tool_calls[0].input == {"q": "x"}
    assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (50, 7)
    assert response.request_id == "req_fake_1"


def test_raw_content_is_replayed_including_thinking_block():
    content = [
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "tool_use", "id": "toolu_1", "name": "a", "input": {"q": "x"}},
    ]
    with FakeMessagesAPI(
        [message(content, "tool_use"), message([{"type": "text", "text": "ok"}])]
    ) as api:
        model = model_for(api)
        first = complete(model)
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": first.raw_content},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "r"}],
            },
        ]
        complete(model, history)
    replayed = api.requests[1]["messages"][1]["content"]
    assert replayed[0]["type"] == "thinking" and replayed[0]["signature"] == "sig"
    assert replayed[1]["id"] == "toolu_1"


def test_refusal_is_normalised():
    reply = message([], "refusal")
    reply["stop_details"] = {"type": "refusal", "category": "cyber", "explanation": None}
    with FakeMessagesAPI([reply]) as api:
        response = complete(model_for(api))
    assert response.stop_reason == "refusal" and response.refusal_category == "cyber"


def test_server_errors_become_llm_error():
    with FakeMessagesAPI([500]) as api, pytest.raises(LLMError, match="500"):
        complete(model_for(api))


def test_bad_request_becomes_llm_error():
    with FakeMessagesAPI([400]) as api, pytest.raises(LLMError, match="rejected"):
        complete(model_for(api))


def test_missing_credentials_error_mentions_how_to_fix(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")
    model = AnthropicModel()
    with pytest.raises(LLMError, match="ant auth login"):
        complete(model)
