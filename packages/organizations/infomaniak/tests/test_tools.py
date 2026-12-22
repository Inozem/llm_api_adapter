"""Infomaniak tool wire contract through the public facade."""

from __future__ import annotations

import json
import asyncio
from unittest.mock import Mock

import pytest
import requests
import requests_mock

from llm_api_adapter.errors.llm_api_error import InvalidToolArgumentsError, ToolChoiceError
from llm_api_adapter.models.messages.chat_message import AIMessage, ToolMessage, UserMessage
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from tests.fixtures.openai_compatible import chat_completion_response, tool_call_sse_lines

KEY = "synthetic-infomaniak-secret"
URL = "https://api.infomaniak.com/2/ai/12345/openai/v1/chat/completions"
WIRE_MODEL = "mistralai/Mistral-Small-4-119B-2603"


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
@pytest.mark.parametrize("choice,parallel", [
    ("auto", False), ("auto", None), (None, False),
    ("none", False), (None, None),
])
def test_apertus_tool_requests_preserve_wire_policy(method, choice, parallel, monkeypatch):
    kwargs = {"product_id": 12345}
    if parallel is not None:
        kwargs["parallel_tool_calls"] = parallel
    if choice is not None:
        kwargs["tool_choice"] = choice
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
        result = _invoke_tool_request(_apertus_adapter(), method, **kwargs)
        body = captured[0] if method in {"achat", "astream_chat"} else json.loads(mocker.last_request.text)
        assert (len(captured) if method in {"achat", "astream_chat"} else mocker.call_count) == 1
        assert body["parallel_tool_calls"] is (parallel if parallel is not None else False)
        if choice is not None:
            assert body["tool_choice"] == choice
        else:
            assert "tool_choice" not in body
        if method in {"stream_chat", "astream_chat"}:
            assert result == ["ok"]
        else:
            assert result.content == "ok"
        assert body["model"] == "swiss-ai/Apertus-v1.5-70B"


@pytest.mark.unit
@pytest.mark.parametrize("method", ["chat", "achat", "stream_chat", "astream_chat"])
@pytest.mark.parametrize("include_tools", [False, True], ids=["without-tools", "with-tools"])
def test_registered_apertus_rejects_parallel_true_before_transport(method, include_tools, monkeypatch):
    post = Mock(side_effect=AssertionError("transport must not be reached"))
    monkeypatch.setattr(requests, "post", post)
    from llm_api_adapter.llms import async_streaming
    require_httpx = Mock(side_effect=AssertionError("async transport must not be reached"))
    monkeypatch.setattr(async_streaming, "_require_httpx", require_httpx)
    kwargs = {"product_id": 12345, "parallel_tool_calls": True}
    if include_tools:
        kwargs.update(tools=[_tool()], tool_choice="auto")
    with pytest.raises(NotImplementedError, match="parallel tool calls"):
        _invoke_tool_request(_apertus_adapter(), method, **kwargs)
    post.assert_not_called()
    require_httpx.assert_not_called()


@pytest.mark.unit
def test_registered_apertus_omits_parallel_option_without_tools():
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(content="ok"))
        _apertus_adapter().chat([UserMessage("hello")], product_id=12345)
    assert "parallel_tool_calls" not in mocker.last_request.json()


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


def _glm_adapter():
    return UniversalLLMAPIAdapter(
        organization="zai",
        service_provider="infomaniak",
        model="glm-5.3-flash",
        api_key=KEY,
    )


_TOOL_PROFILES = {
    "mistral": (None, _adapter, WIRE_MODEL),
    "kimi": ("infomaniak_kimi_profile", _kimi_adapter, "moonshotai/Kimi-K2.6"),
    "apertus": ("infomaniak_apertus_profile", _apertus_adapter, "swiss-ai/Apertus-v1.5-70B"),
    "glm": (None, _glm_adapter, "zai-org/GLM-5.3-Flash"),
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
@pytest.mark.parametrize("choice_kwargs", [{"tool_choice": "auto"}, {}], ids=["auto", "omitted"])
def test_registered_kimi_rejects_auto_and_omitted_tool_choice_before_transport(
    monkeypatch, choice_kwargs
):
    attempts = Mock()
    monkeypatch.setattr(requests, "post", attempts)
    with pytest.raises(ToolChoiceError):
        _kimi_adapter().chat(
            [UserMessage("find")],
            product_id=12345,
            tools=[_tool()],
            **choice_kwargs,
        )
    attempts.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("method", ["chat", "achat", "stream_chat", "astream_chat"])
@pytest.mark.parametrize("choice", ["lookup", "any"])
def test_apertus_rejects_named_and_any_choices_before_io(
    monkeypatch, infomaniak_apertus_profile, method, choice
):
    from types import SimpleNamespace
    from llm_api_adapter.llms import async_streaming

    attempts = []
    import httpx

    def handler(request):
        attempts.append("httpx")
        raise AssertionError("invalid request reached HTTPX")

    monkeypatch.setattr(async_streaming, "_require_httpx", lambda: SimpleNamespace(
        AsyncClient=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        TimeoutException=httpx.TimeoutException,
        HTTPStatusError=httpx.HTTPStatusError,
        RequestError=httpx.RequestError,
    ))
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=chat_completion_response(content="unexpected"))
        with pytest.raises(ToolChoiceError):
            _invoke_tool_request(
                _apertus_adapter(), method, product_id=12345,
                tools=[_tool()], tool_choice=choice, parallel_tool_calls=False,
            )
        assert mocker.call_count == 0
        assert attempts == []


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
        ("glm", "auto", False, "auto", 1),
        ("glm", "any", True, "required", 2),
        ("glm", "lookup", False, {"type": "function", "function": {"name": "lookup"}}, 1),
        ("glm", "none", False, "none", 0),
        ("glm", "omitted", None, None, 1),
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
        if mode == "omitted":
            assert "tool_choice" not in body
        else:
            assert body["tool_choice"] == wire_choice
        if parallel is None:
            assert "parallel_tool_calls" not in body
        else:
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
        kwargs = {"product_id": 12345, "tools": [_tool()]}
        if mode != "omitted":
            kwargs["tool_choice"] = mode
        if parallel is not None:
            kwargs["parallel_tool_calls"] = parallel
        result = adapter.chat([UserMessage("find")], **kwargs)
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
@pytest.mark.parametrize("organization", ["mistral", "kimi", "apertus", "glm"])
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
                finish_reason="stop" if organization == "glm" else "tool_calls",
            )},
            {"json": chat_completion_response(content="Found alpha.")},
        ])
        initial_choice = "auto" if organization == "apertus" else "lookup"
        first = adapter.chat(
            [UserMessage("find alpha")],
            product_id=12345,
            tools=[_tool()],
            tool_choice=initial_choice,
            parallel_tool_calls=False,
        )
        returned_call = first.tool_calls[0]
        assert returned_call.call_id == "call-42"
        if organization == "glm":
            assert first.finish_reason == "stop"
            assert [(call.name, call.call_id, call.arguments) for call in first.tool_calls] == [
                ("lookup", "call-42", {"key": "alpha"})
            ]
        result = adapter.chat(
            [
                UserMessage("find alpha"),
                AIMessage(content=None, tool_calls=first.tool_calls),
                ToolMessage(content="Found it", tool_call_id=returned_call.call_id),
            ],
            product_id=12345,
            tools=[_tool()],
            tool_choice="none",
            **({"parallel_tool_calls": False} if organization == "apertus" else {}),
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
    else:
        assert "parallel_tool_calls" not in followup_body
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
@pytest.mark.parametrize("organization", ["mistral", "apertus", "glm"])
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
                [UserMessage("find")], product_id=12345, tools=[_tool()],
                tool_choice="auto", parallel_tool_calls=False,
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
@pytest.mark.parametrize("organization", ["mistral", "glm"])
def test_stream_delivers_tool_before_single_done_and_returns_it(request, organization):
    adapter, wire_model = _tool_profile(request, organization)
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
        chunks = list(adapter.stream_chat(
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
    assert request_body["model"] == wire_model
    assert request_body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert request_body["parallel_tool_calls"] is False
    assert len(request_body["tools"]) == 1
    assert completed[0].tool_calls[0].name == "lookup"
    assert completed[0].tool_calls[0].call_id == "call-stream"
    assert completed[0].tool_calls[0].arguments == {"key": "x"}


@pytest.mark.unit
@pytest.mark.parametrize("parallel", [True, None], ids=["explicit-parallel", "provider-default"])
def test_glm_parallel_calls_keep_distinct_ids_through_tool_results(parallel):
    second_tool = ToolSpec(
        name="lookup_status", description="Lookup status",
        json_schema={"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    )
    tools = [_tool(), second_tool]
    calls = [
        {"id": "call-alpha", "type": "function", "function": {
            "name": "lookup", "arguments": '{"key":"alpha"}'
        }},
        {"id": "call-beta", "type": "function", "function": {
            "name": "lookup_status", "arguments": '{"key":"beta"}'
        }},
    ]
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, response_list=[
            {"json": chat_completion_response(
                message={"role": "assistant", "content": None, "tool_calls": calls},
                finish_reason="tool_calls",
            )},
            {"json": chat_completion_response(content="Both results received.")},
        ])
        first_kwargs = {"tools": tools, "tool_choice": "auto"}
        if parallel is not None:
            first_kwargs["parallel_tool_calls"] = parallel
        first = _glm_adapter().chat(
            [UserMessage("find alpha and status for beta")], product_id=12345,
            **first_kwargs,
        )
        assert [(call.name, call.call_id, call.arguments) for call in first.tool_calls] == [
            ("lookup", "call-alpha", {"key": "alpha"}),
            ("lookup_status", "call-beta", {"key": "beta"}),
        ]
        result = _glm_adapter().chat(
            [
                UserMessage("find alpha and status for beta"),
                AIMessage(content=None, tool_calls=first.tool_calls),
                ToolMessage(content="alpha found", tool_call_id=first.tool_calls[0].call_id),
                ToolMessage(content="beta active", tool_call_id=first.tool_calls[1].call_id),
            ], product_id=12345, tools=tools, tool_choice="none",
        )
        first_body, followup_body = (json.loads(request.text) for request in mocker.request_history)
    assert first_body["model"] == followup_body["model"] == "zai-org/GLM-5.3-Flash"
    assert first_body["tool_choice"] == "auto"
    if parallel is None:
        assert "parallel_tool_calls" not in first_body
    else:
        assert first_body["parallel_tool_calls"] is True
    assert [tool["function"]["name"] for tool in first_body["tools"]] == ["lookup", "lookup_status"]
    assert [message["tool_call_id"] for message in followup_body["messages"] if message["role"] == "tool"] == [
        first.tool_calls[0].call_id, first.tool_calls[1].call_id
    ]
    assert [message["content"] for message in followup_body["messages"] if message["role"] == "tool"] == [
        "alpha found", "beta active"
    ]
    assert followup_body["tool_choice"] == "none"
    assert "parallel_tool_calls" not in followup_body
    assert result.content == "Both results received."
