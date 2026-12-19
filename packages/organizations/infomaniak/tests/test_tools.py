"""Infomaniak tool wire contract through the public facade."""

from __future__ import annotations

import json

import pytest
import requests_mock

from llm_api_adapter.errors.llm_api_error import InvalidToolArgumentsError
from llm_api_adapter.models.messages.chat_message import AIMessage, ToolMessage, UserMessage
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from tests.fixtures.openai_compatible import chat_completion_response, tool_call_sse_lines

KEY = "synthetic-infomaniak-secret"
URL = "https://api.infomaniak.com/2/ai/12345/openai/v1/chat/completions"
WIRE_MODEL = "mistralai/Mistral-Small-4-119B-2603"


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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "parallel", "wire_choice", "returned_calls"),
    [
        ("auto", False, "auto", 1),
        ("none", False, "none", 0),
        ("any", True, "required", 2),
        ("lookup", False, {"type": "function", "function": {"name": "lookup"}}, 1),
    ],
)
def test_tool_modes_and_parallel_flags_use_coherent_responses(
    mode, parallel, wire_choice, returned_calls
):
    def response(request, context):
        body = json.loads(request.text)
        requested_tools = body["tools"]
        assert body["model"] == WIRE_MODEL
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
        result = _adapter().chat(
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
def test_followup_uses_returned_call_and_matching_tool_result():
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
        adapter = _adapter()
        first = adapter.chat(
            [UserMessage("find alpha")],
            product_id=12345,
            tools=[_tool()],
            tool_choice="lookup",
            parallel_tool_calls=False,
        )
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
        assert result.content == "Found alpha."
        assert mocker.call_count == 2
        first_body, followup_body = (json.loads(request.text) for request in mocker.request_history)
    assert first_body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert first_body["parallel_tool_calls"] is False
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


@pytest.mark.unit
def test_malformed_completed_tool_arguments_raise_public_error():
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
            _adapter().chat(
                [UserMessage("find")], product_id=12345, tools=[_tool()], tool_choice="auto"
            )
        assert mocker.call_count == 1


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
