"""Infomaniak tool wire contract through the public facade."""

from __future__ import annotations

import json
import asyncio

import pytest
import requests_mock
from copy import deepcopy

from llm_api_adapter.errors.llm_api_error import InvalidToolArgumentsError, ToolChoiceError
from llm_api_adapter.models.messages.chat_message import AIMessage, ToolMessage, UserMessage
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from tests.fixtures.openai_compatible import chat_completion_response, tool_call_sse_lines

KEY = "synthetic-infomaniak-secret"
URL = "https://api.infomaniak.com/2/ai/12345/openai/v1/chat/completions"
WIRE_MODEL = "mistralai/Mistral-Small-4-119B-2603"


@pytest.fixture
def restricted_profile(monkeypatch):
    """Install a synthetic serial-tool profile without changing the catalogue."""
    from llm_api_adapter.llm_registry.llm_registry import LLM_REGISTRY, ModelSpec
    from llm_api_adapter.universal_adapter import ORGANIZATION_PLUGIN_DISCOVERY, SERVICE_PROVIDER_REGISTRY
    from llm_api_adapter_infomaniak.registry import ORGANIZATION_DATA
    from llm_api_adapter_infomaniak.registry import MODEL_METADATA, _parse_parallel_tool_calls_allowed

    ORGANIZATION_PLUGIN_DISCOVERY.discover(SERVICE_PROVIDER_REGISTRY, model_registry=LLM_REGISTRY)
    data = {
        "provider_model": "synthetic/Serial-Tool",
        "capability_exceptions": deepcopy(ORGANIZATION_DATA["models"]["mistral-small-2603"]["capability_exceptions"]),
        "limits": {"context_window_tokens": 12345, "max_output_tokens": 2345},
        "pricing_tiers": [{"up_to_prompt_tokens": None, "input_per_1m": 0.7, "output_per_1m": 2.5}],
        "request_rules": [{"handler": "restrict_tool_choice", "arguments": {"allowed_values": ["auto", "none"]}}],
        "parallel_tool_calls_allowed": False,
    }
    profile = ModelSpec.from_dict("synthetic-serial", data, currency="CHF", request_rule_registry=MODEL_METADATA.request_rule_registry)
    monkeypatch.setitem(LLM_REGISTRY.organizations["infomaniak"].models, profile.name, profile)
    from llm_api_adapter_infomaniak import registry
    synthetic_data = deepcopy(ORGANIZATION_DATA)
    synthetic_data["models"][profile.name] = data
    monkeypatch.setattr(registry, "_parallel_tool_calls_allowed", _parse_parallel_tool_calls_allowed(synthetic_data))
    return profile


def _restricted_adapter():
    return UniversalLLMAPIAdapter(organization="swiss-ai", service_provider="infomaniak", model="synthetic-serial", api_key=KEY)


def _invoke_tool_request(adapter, method, **kwargs):
    messages = [UserMessage("find")]
    if method == "chat":
        return adapter.chat(messages, **kwargs)
    if method == "achat":
        return asyncio.run(adapter.achat(messages, **kwargs))
    if method == "stream_chat":
        return list(adapter.stream_chat(messages, **kwargs))
    async def consume():
        return [chunk async for chunk in adapter.astream_chat(messages, **kwargs)]
    return asyncio.run(consume())


@pytest.mark.unit
@pytest.mark.parametrize("method", ["chat", "achat", "stream_chat", "astream_chat"])
@pytest.mark.parametrize("choice,parallel,with_tools,error", [
    ("lookup", None, True, ToolChoiceError),
    ("any", None, True, ToolChoiceError),
    ("auto", True, True, NotImplementedError),
    (None, True, False, NotImplementedError),
])
def test_restricted_failures_precede_every_transport(restricted_profile, method, choice, parallel, with_tools, error, monkeypatch):
    attempts = []
    import httpx
    from types import SimpleNamespace
    from llm_api_adapter.llms import async_streaming
    def handler(request):
        attempts.append("httpx")
        raise AssertionError("invalid request reached HTTPX")
    monkeypatch.setattr(async_streaming, "_require_httpx", lambda: SimpleNamespace(
        AsyncClient=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        TimeoutException=httpx.TimeoutException,
        HTTPStatusError=httpx.HTTPStatusError, RequestError=httpx.RequestError,
    ))
    kwargs = {"product_id": 12345, "tool_choice": choice, "parallel_tool_calls": parallel}
    if with_tools:
        kwargs["tools"] = [_tool()]
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(content="unexpected"))
        with pytest.raises(error):
            _invoke_tool_request(_restricted_adapter(), method, **kwargs)
        assert mocker.call_count == 0
        assert attempts == []


@pytest.mark.unit
@pytest.mark.parametrize("method", ["chat", "achat", "stream_chat", "astream_chat"])
@pytest.mark.parametrize("choice,parallel,with_tools", [
    ("auto", False, True), ("auto", None, True), (None, None, True),
    ("none", None, True), (None, None, False),
])
def test_restricted_serial_tool_requests_preserve_wire_policy(restricted_profile, method, choice, parallel, with_tools, monkeypatch):
    kwargs = {"product_id": 12345}
    if parallel is not None:
        kwargs["parallel_tool_calls"] = parallel
    if choice is not None:
        kwargs["tool_choice"] = choice
    if with_tools:
        kwargs["tools"] = [_tool()]
    httpx = pytest.importorskip("httpx") if method in {"achat", "astream_chat"} else None
    from types import SimpleNamespace
    from llm_api_adapter.llms import async_streaming
    from tests.fixtures.openai_compatible import text_sse_lines
    captured = []
    def handler(request):
        assert str(request.url) == URL
        captured.append(json.loads(request.content))
        if method in {"stream_chat", "astream_chat"}:
            return httpx.Response(200, text="\n".join(text_sse_lines("ok")), headers={"content-type": "text/event-stream"}, request=request)
        return httpx.Response(200, json=chat_completion_response(content="ok"), request=request)
    if httpx is not None:
        monkeypatch.setattr(async_streaming, "_require_httpx", lambda: SimpleNamespace(
            AsyncClient=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            TimeoutException=httpx.TimeoutException,
            HTTPStatusError=httpx.HTTPStatusError,
            RequestError=httpx.RequestError,
        ))
    with requests_mock.Mocker() as mocker:
        if method == "stream_chat":
            mocker.post(URL, text="\n".join(text_sse_lines("ok")), headers={"content-type": "text/event-stream"})
        else:
            mocker.post(URL, json=chat_completion_response(content="ok"))
        result = _invoke_tool_request(_restricted_adapter(), method, **kwargs)
        body = captured[0] if method in {"achat", "astream_chat"} else json.loads(mocker.last_request.text)
        assert (len(captured) if method in {"achat", "astream_chat"} else mocker.call_count) == 1
        assert body.get("parallel_tool_calls") is (False if with_tools else None)
        if choice is None and with_tools:
            assert "tool_choice" not in body
        elif choice is not None:
            assert body["tool_choice"] == choice
        else:
            assert "tool_choice" not in body
        if method in {"stream_chat", "astream_chat"}:
            assert result == ["ok"]
        else:
            assert result.content == "ok"
        assert body["model"] == restricted_profile.provider_model
        if with_tools:
            assert body["parallel_tool_calls"] is False
        else:
            assert "parallel_tool_calls" not in body


def _adapter():
    return UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model="mistral-small-2603",
        api_key=KEY,
    )


def _tool():
    return ToolSpec(
        name="lookup",
        description="Lookup a value",
        json_schema={
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    )


def _kimi_adapter():
    return UniversalLLMAPIAdapter(
        organization="kimi",
        service_provider="infomaniak",
        model="kimi-k2.6",
        api_key=KEY,
    )


def _apertus_adapter():
    return UniversalLLMAPIAdapter(
        organization="swiss-ai",
        service_provider="infomaniak",
        model="apertus-v1.5-70b",
        api_key=KEY,
    )


_TOOL_PROFILES = {
    "mistral": (None, _adapter, WIRE_MODEL),
    "kimi": ("infomaniak_kimi_profile", _kimi_adapter, "moonshotai/Kimi-K2.6"),
    "apertus": ("infomaniak_apertus_profile", _apertus_adapter, "swiss-ai/Apertus-v1.5-70B"),
}


def _tool_profile(request, name):
    fixture_name, adapter_factory, wire_model = _TOOL_PROFILES[name]
    if fixture_name:
        request.getfixturevalue(fixture_name)
    return adapter_factory(), wire_model


@pytest.mark.unit
@pytest.mark.parametrize("method", ["chat", "achat", "stream_chat", "astream_chat"])
@pytest.mark.parametrize("choice_kwargs", [
    pytest.param({"tool_choice": "auto"}, id="string-auto"),
    pytest.param({"tool_choice": {"type": "auto"}}, id="dict-auto"),
    pytest.param({"tool_choice": None}, id="explicit-none"),
    pytest.param({}, id="omitted"),
])
def test_kimi_rejects_auto_forms_before_io_across_all_methods(
    monkeypatch, infomaniak_kimi_profile, method, choice_kwargs
):
    from llm_api_adapter.llms import async_streaming

    attempts = []
    def forbidden_httpx():
        attempts.append("httpx")
        raise AssertionError("invalid tool choice reached HTTPX")
    monkeypatch.setattr(async_streaming, "_require_httpx", forbidden_httpx)
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(content="ok"))
        kwargs = {"tools": [_tool()], **choice_kwargs}
        with pytest.raises(ToolChoiceError, match="auto"):
            adapter = _kimi_adapter()
            if method == "chat":
                adapter.chat([UserMessage("find")], product_id=12345, **kwargs)
            elif method == "achat":
                asyncio.run(adapter.achat([UserMessage("find")], product_id=12345, **kwargs))
            elif method == "stream_chat":
                list(adapter.stream_chat([UserMessage("find")], product_id=12345, **kwargs))
            else:
                async def consume():
                    async for _ in adapter.astream_chat([UserMessage("find")], product_id=12345, **kwargs):
                        pass
                asyncio.run(consume())
        assert mocker.call_count == 0
        assert attempts == []


@pytest.mark.unit
def test_kimi_tool_free_omission_preserves_omitted_wire_choice(infomaniak_kimi_profile):
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(content="ok"))
        response = _kimi_adapter().chat([UserMessage("hello")], product_id=12345)
        assert response.content == "ok"
        assert mocker.call_count == 1
        assert "tool_choice" not in json.loads(mocker.last_request.text)


@pytest.mark.unit
def test_mistral_callable_tool_omission_remains_native_default():
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(content="ok"))
        _adapter().chat([UserMessage("hello")], product_id=12345, tools=[_tool()])
        assert "tool_choice" not in json.loads(mocker.last_request.text)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("organization", "mode", "parallel", "wire_choice", "returned_calls"),
    [
        ("mistral", "auto", False, "auto", 1),
        ("mistral", "none", False, "none", 0),
        ("mistral", "any", True, "required", 2),
        ("mistral", "lookup", False, {"type": "function", "function": {"name": "lookup"}}, 1),
        ("kimi", "none", False, "none", 0),
        ("kimi", "any", True, "required", 2),
        ("kimi", "lookup", False, {"type": "function", "function": {"name": "lookup"}}, 1),
        ("apertus", "auto", False, "auto", 1),
        ("apertus", "none", False, "none", 0),
    ],
)
def test_tool_modes_and_parallel_flags_use_coherent_responses(
    request, organization, mode, parallel, wire_choice, returned_calls
):
    adapter, wire_model = _tool_profile(request, organization)
    def response(request, context):
        body = json.loads(request.text)
        requested_tools = body["tools"]
        assert body["model"] == wire_model
        assert body["tool_choice"] == wire_choice
        assert body["parallel_tool_calls"] is parallel
        assert requested_tools == [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Lookup a value",
                "parameters": _tool().json_schema,
            },
        }]
        if mode == "none":
            return chat_completion_response(content="No tool needed.")
        tool_calls = [{
            "id": f"call-{index}",
            "type": "function",
            "function": {
                "name": "lookup",
                "arguments": json.dumps({"key": f"k{index}"}),
            },
        } for index in range(1, returned_calls + 1)]
        return chat_completion_response(
            message={"role": "assistant", "content": None, "tool_calls": tool_calls},
            finish_reason="tool_calls",
        )

    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=response)
        result = adapter.chat(
            [UserMessage("find")],
            product_id=12345,
            tools=[_tool()],
            tool_choice=mode,
            parallel_tool_calls=parallel,
        )
        assert mocker.call_count == 1
        assert mocker.last_request.url == URL
        assert mocker.last_request.headers["Authorization"] == f"Bearer {KEY}"
    assert len(result.tool_calls or []) == returned_calls
    if returned_calls:
        assert [call.name for call in result.tool_calls] == ["lookup"] * returned_calls
        assert [call.call_id for call in result.tool_calls] == [
            f"call-{index}" for index in range(1, returned_calls + 1)
        ]
        assert [call.arguments for call in result.tool_calls] == [
            {"key": f"k{index}"} for index in range(1, returned_calls + 1)
        ]
    else:
        assert result.content == "No tool needed."


@pytest.mark.unit
@pytest.mark.parametrize("organization", ["mistral", "kimi", "apertus"])
def test_followup_uses_returned_call_and_matching_tool_result(request, organization):
    adapter, wire_model = _tool_profile(request, organization)
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, response_list=[
            {"json": chat_completion_response(
                message={"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call-42",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"key":"alpha"}'},
                }]},
                finish_reason="tool_calls",
            )},
            {"json": chat_completion_response(content="Found alpha.")},
        ])
        initial_choice = "auto" if organization == "apertus" else "lookup"
        first_kwargs = {"product_id": 12345, "tools": [_tool()], "tool_choice": initial_choice}
        if organization != "apertus":
            first_kwargs["parallel_tool_calls"] = False
        first = adapter.chat([UserMessage("find alpha")], **first_kwargs)
        returned_call = first.tool_calls[0]
        assert returned_call.call_id == "call-42"
        result = adapter.chat(
            [
                UserMessage("find alpha"),
                AIMessage(content=None, tool_calls=first.tool_calls),
                ToolMessage(content="Found it", tool_call_id=returned_call.call_id),
            ],
            product_id=12345,
            tools=[_tool()],
            tool_choice="none",
        )
        assert [call.name for call in first.tool_calls] == ["lookup"]
        assert [call.arguments for call in first.tool_calls] == [{"key": "alpha"}]
        assert len(first.tool_calls) == 1
        assert result.content == "Found alpha."
        assert mocker.call_count == 2
        first_body, followup_body = (json.loads(request.text) for request in mocker.request_history)
    expected_choice = "auto" if organization == "apertus" else {"type": "function", "function": {"name": "lookup"}}
    assert first_body["tool_choice"] == expected_choice
    assert first_body["parallel_tool_calls"] is False
    if organization == "apertus":
        assert followup_body["parallel_tool_calls"] is False
    assert followup_body["tool_choice"] == "none"
    assert followup_body["messages"][-2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call-42",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"key": "alpha"}'},
        }],
    }
    assert followup_body["messages"][-1] == {
        "role": "tool", "tool_call_id": "call-42", "content": "Found it"
    }
    assert first_body["model"] == followup_body["model"] == wire_model


@pytest.mark.unit
@pytest.mark.parametrize("organization", ["mistral", "apertus"])
def test_malformed_completed_tool_arguments_raise_public_error(request, organization):
    adapter, wire_model = _tool_profile(request, organization)
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(
            message={"role": "assistant", "content": None, "tool_calls": [{
                "id": "call-bad",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"key":'},
            }]},
            finish_reason="tool_calls",
        ))
        with pytest.raises(InvalidToolArgumentsError):
            adapter.chat(
                [UserMessage("find")], product_id=12345, tools=[_tool()], tool_choice="auto"
            )
        assert mocker.call_count == 1
        assert json.loads(mocker.last_request.text)["model"] == wire_model


@pytest.mark.unit
def test_tool_call_finish_without_call_data_does_not_invent_a_call(infomaniak_apertus_profile):
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(
            message={"role": "assistant", "content": None},
            finish_reason="tool_calls",
        ))
        with pytest.warns(UserWarning, match="OpenAI returned empty content"):
            response = _apertus_adapter().chat(
                [UserMessage("find")], product_id=12345, tools=[_tool()], tool_choice="auto"
            )

    assert mocker.call_count == 1
    body = json.loads(mocker.last_request.text)
    assert body["model"] == "swiss-ai/Apertus-v1.5-70B"
    assert body["tool_choice"] == "auto"
    assert body["parallel_tool_calls"] is False
    assert response.finish_reason == "tool_calls"
    assert response.tool_calls in (None, [])
    assert response.content is None


@pytest.mark.unit
def test_stream_delivers_tool_before_single_done_and_returns_it():
    lines = tool_call_sse_lines(
        "lookup",
        '{"key":"x"}',
        name_fragments=["lookup"],
        argument_fragments=['{"ke', 'y":"x"}'],
        call_id="call-stream",
    )
    body = "\n".join(lines)
    order = []
    completed = []
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, status_code=200, text=body, headers={"content-type": "text/event-stream"})
        chunks = list(_adapter().stream_chat(
            [UserMessage("find")],
            product_id=12345,
            tools=[_tool()],
            tool_choice="lookup",
            parallel_tool_calls=False,
            on_tool_call=lambda call: order.append("tool"),
            on_done=lambda response: (order.append("done"), completed.append(response)),
        ))
        assert mocker.call_count == 1
        request_body = json.loads(mocker.last_request.text)
    assert chunks == []
    assert order == ["tool", "done"]
    assert request_body["model"] == WIRE_MODEL
    assert request_body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert request_body["parallel_tool_calls"] is False
    assert len(request_body["tools"]) == 1
    assert completed[0].tool_calls[0].name == "lookup"
    assert completed[0].tool_calls[0].call_id == "call-stream"
    assert completed[0].tool_calls[0].arguments == {"key": "x"}
