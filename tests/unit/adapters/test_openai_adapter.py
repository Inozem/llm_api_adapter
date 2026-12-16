from unittest.mock import patch

import pytest

from src.llm_api_adapter.adapters.openai_adapter import OpenAIAdapter
from src.llm_api_adapter.errors.llm_api_error import JSONSchemaError, LLMAPIError
from src.llm_api_adapter.llms.openai.sync_client import OpenAISyncClient
from src.llm_api_adapter.models.messages.chat_message import Prompt, UserMessage
from src.llm_api_adapter.models.responses.chat_response import ChatResponse, Usage
from src.llm_api_adapter.llm_registry.llm_registry import Pricing
from src.llm_api_adapter.models.tools import ToolSpec
from src.llm_api_adapter.llms.streaming import SSEEvent


@pytest.fixture
def adapter():
    return OpenAIAdapter(
        api_key="test_api_key",
        model="gpt-5.2",
    )


@pytest.fixture
def legacy_adapter():
    return OpenAIAdapter(
        api_key="test_api_key",
        model="gpt-4o",
    )


@pytest.mark.parametrize(
    "temperature,max_tokens,top_p,valid",
    [
        (1.0, 256, 1.0, True),
        (-0.1, 256, 1.0, False),
        (2.1, 256, 1.0, False),
        (0.0, 256, 1.0, True),
        (1.0, 256, -0.1, False),
        (1.0, 256, 1.1, False),
    ],
)
@pytest.mark.unit
def test_parameter_validation(adapter, temperature, max_tokens, top_p, valid):
    if valid:
        temp_result = adapter._validate_parameter(
            "temperature", temperature, 0, 2
        )
        top_p_result = adapter._validate_parameter("top_p", top_p, 0, 1)
        assert temp_result == temperature
        assert top_p_result == top_p
    else:
        if temperature < 0 or temperature > 2:
            with pytest.raises(ValueError):
                adapter._validate_parameter("temperature", temperature, 0, 2)
        if top_p < 0 or top_p > 1:
            with pytest.raises(ValueError):
                adapter._validate_parameter("top_p", top_p, 0, 1)


@pytest.mark.unit
def test_chat_handles_llmapi_error(adapter):
    messages = [Prompt("system prompt"), UserMessage("hello")]
    with patch.object(
        OpenAISyncClient,
        "complete",
        side_effect=LLMAPIError("API error"),
    ), patch.object(adapter, "handle_error") as mock_handle_error:
        adapter.chat(messages)
        mock_handle_error.assert_called_once()


@pytest.mark.unit
def test_chat_handles_generic_exception(adapter):
    messages = [Prompt("system prompt"), UserMessage("hello")]
    with patch.object(
        OpenAISyncClient,
        "complete",
        side_effect=Exception("Generic error"),
    ), patch.object(adapter, "handle_error") as mock_handle_error:
        adapter.chat(messages)
        mock_handle_error.assert_called_once()


@pytest.mark.unit
def test_pricing_is_applied_when_present_for_responses_api(adapter):
    adapter.pricing = Pricing.from_dict(
        [{"up_to_prompt_tokens": None, "input_per_1m": 1_000, "output_per_1m": 2_000}],
        currency="USD",
    )
    fake_response = {"some": "openai response"}
    fake_chat_response = ChatResponse(usage=Usage(10, 20, 30))

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_client,
        patch.object(
            ChatResponse,
            "from_openai_responses_response",
            return_value=fake_chat_response,
        ) as mock_from,
        patch.object(ChatResponse, "apply_pricing") as mock_apply,
    ):
        result = adapter.chat([UserMessage("hi")], max_tokens=10)

    mock_client.assert_called_once()
    mock_from.assert_called_once_with(fake_response)
    mock_apply.assert_called_once_with(
        price_input_per_token=adapter.pricing.tiers[0].in_per_token,
        price_output_per_token=adapter.pricing.tiers[0].out_per_token,
        currency=adapter.pricing.currency,
    )
    assert result is fake_chat_response


@pytest.mark.unit
def test_chat_extracts_provider_reported_automatic_cache_usage():
    cache_adapter = OpenAIAdapter(api_key="test_api_key", model="gpt-5.6-sol")
    response = {
        "id": "resp_cache",
        "model": "gpt-5.6-sol",
        "status": "completed",
        "usage": {
            "input_tokens": 15,
            "output_tokens": 2,
            "total_tokens": 17,
            "input_tokens_details": {
                "cached_tokens": 4,
                "cache_write_tokens": 3,
            },
        },
        "output": [{
            "type": "message",
            "content": [{"type": "output_text", "text": "cached"}],
        }],
    }

    with patch.object(OpenAISyncClient, "complete", return_value=response):
        result = cache_adapter.chat([UserMessage("hi")])

    assert result.usage.input_tokens == 15
    assert result.usage.cached_tokens == 4
    assert result.usage.cache_write_tokens == 3


@pytest.mark.unit
@pytest.mark.parametrize(
    ("use_responses_api", "details_field"),
    ((False, "prompt_tokens_details"), (True, "input_tokens_details")),
)
@pytest.mark.parametrize(
    ("cache_field", "reported_value", "expected_value"),
    (
        ("cached_tokens", 0, 0),
        ("cache_write_tokens", 0, 0),
        ("cached_tokens", -1, None),
        ("cache_write_tokens", True, None),
        ("cached_tokens", 1.5, None),
        ("cache_write_tokens", "4", None),
    ),
)
def test_openai_payload_parser_accepts_only_confirmed_cache_token_counts(
    adapter,
    use_responses_api,
    details_field,
    cache_field,
    reported_value,
    expected_value,
):
    usage = (
        {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        if use_responses_api
        else {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    )
    usage[details_field] = {cache_field: reported_value}
    response = (
        {
            "usage": usage,
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "ok"}],
            }],
        }
        if use_responses_api
        else {
            "usage": usage,
            "choices": [{"message": {"content": "ok"}}],
        }
    )

    chat_response = adapter._parse_chat_response(
        response,
        use_responses_api=use_responses_api,
        capture_reasoning=False,
    )

    attribute = (
        "cached_tokens" if cache_field == "cached_tokens" else "cache_write_tokens"
    )
    assert getattr(chat_response.usage, attribute) == expected_value


@pytest.mark.unit
def test_pricing_is_applied_when_present_for_legacy_api(legacy_adapter):
    legacy_adapter.pricing = Pricing.from_dict(
        [
            {
                "up_to_prompt_tokens": None,
                "input_per_1m": 1_000,
                "output_per_1m": 2_000,
            }
        ],
        currency="USD",
    )
    fake_response = {"some": "openai response"}
    fake_chat_response = ChatResponse(usage=Usage(10, 20, 30))

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_client,
        patch.object(
            ChatResponse,
            "from_openai_response",
            return_value=fake_chat_response,
        ) as mock_from,
        patch.object(ChatResponse, "apply_pricing") as mock_apply,
    ):
        result = legacy_adapter.chat([UserMessage("hi")], max_tokens=10)

    mock_client.assert_called_once()
    mock_from.assert_called_once_with(fake_response)
    mock_apply.assert_called_once_with(
        price_input_per_token=legacy_adapter.pricing.tiers[0].in_per_token,
        price_output_per_token=legacy_adapter.pricing.tiers[0].out_per_token,
        currency=legacy_adapter.pricing.currency,
    )
    assert result is fake_chat_response


@pytest.mark.unit
def test_chat_responses_api_builds_expected_params(adapter):
    fake_response = {"id": "resp_123"}
    fake_chat_response = ChatResponse(response_id="prev_123")
    expected_previous_response = ChatResponse(response_id="prev_123")

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete,
        patch.object(
            ChatResponse,
            "from_openai_responses_response",
            return_value=fake_chat_response,
        ) as mock_from,
    ):
        result = adapter.chat(
            [Prompt("system prompt"), UserMessage("hello")],
            max_tokens=42,
            temperature=0.7,
            top_p=0.9,
            previous_response=expected_previous_response,
        )

    assert result is fake_chat_response
    mock_from.assert_called_once_with(fake_response)

    _, kwargs = mock_complete.call_args
    assert kwargs["model"] == "gpt-5.2"
    assert kwargs["max_tokens"] == 42
    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.9
    assert kwargs["previous_response_id"] == "prev_123"
    assert "input" in kwargs
    assert "instructions" in kwargs
    assert "messages" not in kwargs
    assert "parallel_tool_calls" not in kwargs


@pytest.mark.unit
def test_chat_responses_api_capture_reasoning_is_opt_in_and_normalized(adapter):
    fake_response = {
        "id": "resp_123",
        "model": "gpt-5",
        "status": "completed",
        "output": [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Plan"}],
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Answer"}],
            },
        ],
    }

    with patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete:
        result = adapter.chat(
            [UserMessage("hi")],
            capture_reasoning=True,
        )

    assert mock_complete.call_args.kwargs["capture_reasoning"] is True
    assert [event.text for event in result.reasoning_events] == ["Plan"]
    assert result.reasoning_events[0].kind == "summary"


@pytest.mark.unit
def test_chat_legacy_capture_reasoning_does_not_add_responses_field(legacy_adapter):
    fake_response = {
        "model": "gpt-4o",
        "choices": [{"message": {"content": "Answer"}}],
    }

    with patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete:
        result = legacy_adapter.chat(
            [UserMessage("hi")],
            capture_reasoning=True,
        )

    assert "capture_reasoning" not in mock_complete.call_args.kwargs
    assert result.reasoning_events == []


@pytest.mark.unit
def test_chat_legacy_api_builds_expected_params(legacy_adapter):
    fake_response = {"id": "chatcmpl_123"}
    fake_chat_response = ChatResponse()

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete,
        patch.object(
            ChatResponse,
            "from_openai_response",
            return_value=fake_chat_response,
        ) as mock_from,
    ):
        result = legacy_adapter.chat(
            [Prompt("system prompt"), UserMessage("hello")],
            max_tokens=33,
            temperature=0.5,
            top_p=0.8,
            parallel_tool_calls=True,
        )

    assert result is fake_chat_response
    mock_from.assert_called_once_with(fake_response)

    _, kwargs = mock_complete.call_args
    assert kwargs["model"] == "gpt-4o"
    assert kwargs["max_tokens"] == 33
    assert kwargs["temperature"] == 0.5
    assert kwargs["top_p"] == 0.8
    assert kwargs["parallel_tool_calls"] is True
    assert "messages" in kwargs
    assert "input" not in kwargs
    assert "instructions" not in kwargs
    assert "previous_response_id" not in kwargs


@pytest.mark.unit
def test_chat_responses_api_omits_instructions_when_none(adapter):
    fake_response = {"id": "resp_123"}
    fake_chat_response = ChatResponse()

    with (
        patch.object(
            adapter,
            "_normalize_messages",
        ) as mock_normalize_messages,
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete,
        patch.object(
            ChatResponse,
            "from_openai_responses_response",
            return_value=fake_chat_response,
        ),
    ):
        normalized_messages = mock_normalize_messages.return_value
        normalized_messages.to_openai_responses_input.return_value = [{"role": "user", "content": "hi"}]
        normalized_messages.to_openai_responses_instructions.return_value = None

        adapter.chat([UserMessage("hi")])

    _, kwargs = mock_complete.call_args
    assert "instructions" not in kwargs


@pytest.mark.unit
def test_chat_without_pricing_does_not_call_apply_pricing(adapter):
    adapter.pricing = None
    fake_response = {"id": "resp_123"}
    fake_chat_response = ChatResponse()

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response),
        patch.object(
            ChatResponse,
            "from_openai_responses_response",
            return_value=fake_chat_response,
        ),
        patch.object(ChatResponse, "apply_pricing") as mock_apply,
    ):
        result = adapter.chat([UserMessage("hi")])

    assert result is fake_chat_response
    mock_apply.assert_not_called()


@pytest.mark.unit
def test_chat_calls_validate_tools_and_normalize_tool_choice(adapter):
    fake_response = {"id": "resp_123"}
    fake_chat_response = ChatResponse()
    tools = [
        ToolSpec(
            name="get_weather",
            description="Get weather",
            json_schema={"type": "object", "properties": {}},
        )
    ]

    with (
        patch.object(adapter, "_validate_tools") as mock_validate_tools,
        patch.object(adapter, "_normalize_tool_choice", return_value="auto") as mock_normalize_tool_choice,
        patch.object(OpenAISyncClient, "complete", return_value=fake_response),
        patch.object(
            ChatResponse,
            "from_openai_responses_response",
            return_value=fake_chat_response,
        ),
    ):
        adapter.chat(
            [UserMessage("hi")],
            tools=tools,
            tool_choice="auto",
        )

    mock_validate_tools.assert_called_once_with(tools)
    mock_normalize_tool_choice.assert_called_once_with("auto", tools)


@pytest.mark.unit
def test_chat_passes_responses_tools_and_tool_choice(adapter):
    fake_response = {"id": "resp_123"}
    fake_chat_response = ChatResponse()
    tools = [
        ToolSpec(
            name="get_weather",
            description="Get weather",
            json_schema={"type": "object", "properties": {}},
        )
    ]

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete,
        patch.object(
            ChatResponse,
            "from_openai_responses_response",
            return_value=fake_chat_response,
        ),
    ):
        adapter.chat(
            [UserMessage("hi")],
            tools=tools,
            tool_choice="get_weather",
        )

    _, kwargs = mock_complete.call_args
    assert kwargs["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {}},
        }
    ]
    assert kwargs["tool_choice"] == {
        "type": "function",
        "name": "get_weather",
    }


@pytest.mark.unit
def test_chat_passes_legacy_tools_and_tool_choice(legacy_adapter):
    fake_response = {"id": "chatcmpl_123"}
    fake_chat_response = ChatResponse()
    tools = [
        ToolSpec(
            name="get_weather",
            description="Get weather",
            json_schema={"type": "object", "properties": {}},
        )
    ]

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete,
        patch.object(
            ChatResponse,
            "from_openai_response",
            return_value=fake_chat_response,
        ),
    ):
        legacy_adapter.chat(
            [UserMessage("hi")],
            tools=tools,
            tool_choice="get_weather",
        )

    _, kwargs = mock_complete.call_args
    assert kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    assert kwargs["tool_choice"] == {
        "type": "function",
        "function": {"name": "get_weather"},
    }


@pytest.mark.unit
def test_map_tools_to_openai_returns_none_for_empty(adapter):
    assert adapter._map_tools_to_openai(None) is None
    assert adapter._map_tools_to_openai([]) is None


@pytest.mark.unit
def test_map_tools_to_openai_maps_description(adapter):
    tools = [
        ToolSpec(
            name="get_weather",
            description="Get weather",
            json_schema={"type": "object", "properties": {"city": {"type": "string"}}},
        )
    ]

    result = adapter._map_tools_to_openai(tools)

    assert result == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]


@pytest.mark.unit
def test_map_tools_to_openai_omits_description_when_missing(adapter):
    tools = [
        ToolSpec(
            name="get_weather",
            description=None,
            json_schema={"type": "object", "properties": {}},
        )
    ]

    result = adapter._map_tools_to_openai(tools)

    assert result == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


@pytest.mark.unit
def test_map_tool_choice_to_openai(adapter):
    assert adapter._map_tool_choice_to_openai(None) is None
    assert adapter._map_tool_choice_to_openai("auto") == "auto"
    assert adapter._map_tool_choice_to_openai("none") == "none"
    assert adapter._map_tool_choice_to_openai("any") == "required"
    assert adapter._map_tool_choice_to_openai("get_weather") == {
        "type": "function",
        "function": {"name": "get_weather"},
    }


@pytest.mark.unit
def test_map_tools_to_openai_responses_returns_none_for_empty(adapter):
    assert adapter._map_tools_to_openai_responses(None) is None
    assert adapter._map_tools_to_openai_responses([]) is None


@pytest.mark.unit
def test_map_tools_to_openai_responses_maps_tool(adapter):
    tools = [
        ToolSpec(
            name="get_weather",
            description="Get weather",
            json_schema={"type": "object", "properties": {"city": {"type": "string"}}},
        )
    ]

    result = adapter._map_tools_to_openai_responses(tools)

    assert result == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
    ]


@pytest.mark.unit
def test_map_tool_choice_to_openai_responses(adapter):
    assert adapter._map_tool_choice_to_openai_responses(None) is None
    assert adapter._map_tool_choice_to_openai_responses("auto") == "auto"
    assert adapter._map_tool_choice_to_openai_responses("none") == "none"
    assert adapter._map_tool_choice_to_openai_responses("any") == "required"
    assert adapter._map_tool_choice_to_openai_responses("get_weather") == {
        "type": "function",
        "name": "get_weather",
    }


@pytest.mark.unit
def test_map_tool_choice_to_openai_responses_passthrough_non_string(adapter):
    tool_choice = {"type": "function", "name": "get_weather"}
    assert adapter._map_tool_choice_to_openai_responses(tool_choice) is tool_choice


# ---------------------------
# json_schema
# ---------------------------

@pytest.mark.unit
def test_chat_responses_api_passes_json_schema_in_text_param(adapter):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    fake_response = {"id": "resp_123"}
    fake_chat_response = ChatResponse(content='{"name": "test"}')

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete,
        patch.object(
            ChatResponse,
            "from_openai_responses_response",
            return_value=fake_chat_response,
        ),
    ):
        result = adapter.chat([UserMessage("hi")], json_schema=schema)

    _, kwargs = mock_complete.call_args
    assert "text" in kwargs
    fmt = kwargs["text"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["strict"] is True
    assert "schema" in fmt
    assert result.parsed_json == {"name": "test"}


@pytest.mark.unit
def test_chat_legacy_api_passes_json_schema_in_response_format(legacy_adapter):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    fake_response = {"id": "chatcmpl_123"}
    fake_chat_response = ChatResponse(content='{"name": "test"}')

    with (
        patch.object(OpenAISyncClient, "complete", return_value=fake_response) as mock_complete,
        patch.object(
            ChatResponse,
            "from_openai_response",
            return_value=fake_chat_response,
        ),
    ):
        result = legacy_adapter.chat([UserMessage("hi")], json_schema=schema)

    _, kwargs = mock_complete.call_args
    assert "response_format" in kwargs
    rf = kwargs["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True
    assert "schema" in rf["json_schema"]
    assert result.parsed_json == {"name": "test"}


@pytest.mark.unit
def test_stream_chat_legacy_normalizes_deltas_tool_calls_and_callbacks(legacy_adapter):
    events = iter([
        SSEEvent(data={
            "id": "chatcmpl_123",
            "model": "gpt-4o",
            "created": 42,
            "choices": [{"index": 0, "delta": {"content": "Hello"}}],
        }, event=None),
        SSEEvent(data={
            "choices": [{
                "index": 0,
                "delta": {"content": "!", "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":"},
                }]},
            }],
        }, event=None),
        SSEEvent(data={
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"arguments": "\"Tel Aviv\"}"},
                }]},
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
        }, event=None),
    ])
    callbacks = []
    done = []
    tool = ToolSpec(name="get_weather", json_schema={"type": "object"})

    with patch.object(OpenAISyncClient, "stream", return_value=events) as mock_stream:
        deltas = list(legacy_adapter.stream_chat(
            [UserMessage("hi")],
            tools=[tool],
            on_delta=lambda delta: callbacks.append(("delta", delta)),
            on_tool_call=lambda call: callbacks.append(("tool", call)),
            on_done=lambda response: (callbacks.append(("done", response)), done.append(response)),
        ))

    assert deltas == ["Hello", "!"]
    assert [kind for kind, _ in callbacks] == ["delta", "delta", "tool", "done"]
    response = done[0]
    assert response.content == "Hello!"
    assert response.finish_reason == "tool_calls"
    assert response.usage.total_tokens == 7
    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "Tel Aviv"}
    assert mock_stream.call_args.kwargs["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.unit
def test_stream_chat_responses_uses_completed_response(adapter):
    events = iter([
        SSEEvent(
            event="response.output_text.delta",
            data={"type": "response.output_text.delta", "delta": "Hello"},
        ),
        SSEEvent(
            event="response.completed",
            data={
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "model": "gpt-5",
                    "status": "completed",
                    "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                    "output": [{
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Hello"}],
                    }, {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "get_weather",
                        "arguments": "{\"city\": \"Tel Aviv\"}",
                    }],
                },
            },
        ),
    ])
    done = []
    tool_calls = []

    with patch.object(OpenAISyncClient, "stream", return_value=events) as mock_stream:
        assert list(adapter.stream_chat(
            [UserMessage("hi")],
            on_done=done.append,
            on_tool_call=tool_calls.append,
        )) == ["Hello"]

    assert mock_stream.call_args.kwargs["input"] == [{"role": "user", "content": "hi"}]
    assert done[0].response_id == "resp_123"
    assert done[0].usage.total_tokens == 3
    assert tool_calls[0].arguments == {"city": "Tel Aviv"}


@pytest.mark.unit
def test_stream_chat_responses_separates_reasoning_events_from_visible_text(adapter):
    events = iter([
        SSEEvent(
            event="response.reasoning_summary_text.delta",
            data={
                "type": "response.reasoning_summary_text.delta",
                "delta": "Plan",
            },
        ),
        SSEEvent(
            event="response.reasoning_text.delta",
            data={
                "type": "response.reasoning_text.delta",
                "delta": "Details",
            },
        ),
        SSEEvent(
            event="response.output_text.delta",
            data={"type": "response.output_text.delta", "delta": "Answer"},
        ),
        SSEEvent(
            event="response.completed",
            data={
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "model": "gpt-5",
                    "status": "completed",
                    "output": [
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": "Plan"}],
                            "content": [{"type": "reasoning_text", "text": "Details"}],
                        },
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Answer"}],
                        },
                    ],
                },
            },
        ),
    ])
    reasoning = []
    deltas = []
    done = []

    with patch.object(OpenAISyncClient, "stream", return_value=events) as mock_stream:
        output = list(adapter.stream_chat(
            [UserMessage("hi")],
            capture_reasoning=True,
            on_reasoning=reasoning.append,
            on_delta=deltas.append,
            on_done=done.append,
        ))

    assert output == ["Answer"]
    assert deltas == ["Answer"]
    assert [(event.text, event.kind, event.index) for event in reasoning] == [
        ("Plan", "summary", 0),
        ("Details", "content", 1),
    ]
    assert done[0].reasoning_events == reasoning
    assert mock_stream.call_args.kwargs["capture_reasoning"] is True


@pytest.mark.unit
def test_stream_chat_responses_attaches_late_usage_to_final_buffered_chunk(adapter):
    events = iter([
        SSEEvent(
            event="response.output_text.delta",
            data={"type": "response.output_text.delta", "delta": "Hello"},
        ),
        SSEEvent(
            event="response.completed",
            data={
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "model": "gpt-5",
                    "status": "completed",
                    "usage": {
                        "input_tokens": 2,
                        "output_tokens": 4,
                        "total_tokens": 6,
                        "input_tokens_details": {
                            "cached_tokens": 1,
                            "cache_write_tokens": 2,
                        },
                    },
                    "output": [{
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Hello"}],
                    }],
                },
            },
        ),
    ])
    chunks = []
    done = []

    with patch.object(OpenAISyncClient, "stream", return_value=events):
        output = list(adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=10,
            on_chunk=chunks.append,
            on_done=done.append,
        ))

    assert output == ["Hello"]
    expected_usage = Usage(
        input_tokens=2,
        output_tokens=4,
        total_tokens=6,
        cached_tokens=1,
        cache_write_tokens=2,
    )
    assert chunks[0].usage == expected_usage
    assert chunks[0].output_tokens_delta == 4
    assert done[0].content == "Hello"
    assert done[0].usage == expected_usage


@pytest.mark.unit
def test_stream_chat_legacy_keeps_chunk_usage_optional_when_absent(legacy_adapter):
    events = iter([
        SSEEvent(
            data={"choices": [{"index": 0, "delta": {"content": "Hello"}}]},
            event=None,
        ),
    ])
    chunks = []
    done = []

    with patch.object(OpenAISyncClient, "stream", return_value=events):
        output = list(legacy_adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=10,
            on_chunk=chunks.append,
            on_done=done.append,
        ))

    assert output == ["Hello"]
    assert chunks[0].usage is None
    assert chunks[0].output_tokens_delta is None
    assert done[0].content == "Hello"


@pytest.mark.unit
def test_stream_chat_legacy_calculates_cumulative_usage_deltas(legacy_adapter):
    events = iter([
        SSEEvent(
            data={"choices": [{"index": 0, "delta": {"content": "He"}}]},
            event=None,
        ),
        SSEEvent(
            data={
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                "choices": [],
            },
            event=None,
        ),
        SSEEvent(
            data={"choices": [{"index": 0, "delta": {"content": "llo"}}]},
            event=None,
        ),
        SSEEvent(
            data={
                "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
                "choices": [],
            },
            event=None,
        ),
        SSEEvent(
            data={"choices": [{"index": 0, "delta": {"content": "world"}}]},
            event=None,
        ),
        SSEEvent(
            data={
                "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
                "choices": [],
            },
            event=None,
        ),
    ])
    chunks = []
    done = []

    with patch.object(OpenAISyncClient, "stream", return_value=events):
        output = list(legacy_adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=4,
            on_chunk=chunks.append,
            on_done=done.append,
        ))

    assert output == ["Hell", "owor", "ld"]
    assert [chunk.usage for chunk in chunks] == [
        Usage(input_tokens=3, output_tokens=2, total_tokens=5),
        Usage(input_tokens=3, output_tokens=5, total_tokens=8),
        Usage(input_tokens=3, output_tokens=5, total_tokens=8),
    ]
    assert [chunk.output_tokens_delta for chunk in chunks] == [2, 3, 0]
    assert done[0].content == "Helloworld"
    assert done[0].usage == Usage(input_tokens=3, output_tokens=5, total_tokens=8)


@pytest.mark.unit
def test_stream_chat_buffers_text_and_orders_chunk_callbacks(legacy_adapter):
    events = iter([
        SSEEvent(data={"choices": [{"index": 0, "delta": {"content": "He"}}]}, event=None),
        SSEEvent(data={"choices": [{"index": 0, "delta": {"content": "llo"}}]}, event=None),
        SSEEvent(data={
            "choices": [{
                "index": 0,
                "delta": {"content": "!"},
                "finish_reason": "stop",
            }],
        }, event=None),
    ])
    order = []
    yielded = []

    with patch.object(OpenAISyncClient, "stream", return_value=events):
        for text in legacy_adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=4,
            on_chunk=lambda chunk: order.append(("chunk", chunk.text)),
            on_delta=lambda text: order.append(("delta", text)),
            on_done=lambda response: order.append(("done", response.content)),
        ):
            yielded.append(text)
            order.append(("yield", text))

    assert yielded == ["Hell", "o!"]
    assert "".join(yielded) == "Hello!"
    assert order == [
        ("chunk", "Hell"),
        ("delta", "Hell"),
        ("yield", "Hell"),
        ("chunk", "o!"),
        ("delta", "o!"),
        ("yield", "o!"),
        ("done", "Hello!"),
    ]


@pytest.mark.unit
def test_stream_chat_does_not_treat_callback_errors_as_provider_errors(legacy_adapter):
    events = iter([
        SSEEvent(data={"choices": [{"index": 0, "delta": {"content": "Hello"}}]}, event=None),
    ])

    with (
        patch.object(OpenAISyncClient, "stream", return_value=events),
        patch.object(legacy_adapter, "handle_error") as handle_error,
        pytest.raises(RuntimeError, match="callback failed"),
    ):
        list(legacy_adapter.stream_chat(
            [UserMessage("hi")],
            on_delta=lambda _: (_ for _ in ()).throw(RuntimeError("callback failed")),
        ))

    handle_error.assert_not_called()


@pytest.mark.unit
def test_stream_chat_skips_on_done_when_closed_early(legacy_adapter):
    closed = []

    def events():
        try:
            yield SSEEvent(
                data={"choices": [{"index": 0, "delta": {"content": "Hello"}}]},
                event=None,
            )
            yield SSEEvent(
                data={"choices": [{"index": 0, "delta": {"content": " world"}}]},
                event=None,
            )
        finally:
            closed.append(True)

    done = []
    with patch.object(OpenAISyncClient, "stream", return_value=events()):
        stream = legacy_adapter.stream_chat([UserMessage("hi")], on_done=done.append)
        assert next(stream) == "Hello"
        stream.close()

    assert closed == [True]
    assert done == []


@pytest.mark.unit
def test_stream_chat_does_not_flush_buffer_when_closed_early(legacy_adapter):
    closed = []

    def events():
        try:
            yield SSEEvent(
                data={"choices": [{"index": 0, "delta": {"content": "Hell"}}]},
                event=None,
            )
            yield SSEEvent(
                data={"choices": [{"index": 0, "delta": {"content": "o"}}]},
                event=None,
            )
            yield SSEEvent(
                data={"choices": [{"index": 0, "delta": {"content": "world"}}]},
                event=None,
            )
        finally:
            closed.append(True)

    done = []
    with patch.object(OpenAISyncClient, "stream", return_value=events()):
        stream = legacy_adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=4,
            on_done=done.append,
        )
        assert next(stream) == "Hell"
        assert next(stream) == "owor"
        stream.close()

    assert closed == [True]
    assert done == []


@pytest.mark.unit
def test_stream_chat_does_not_flush_buffer_when_finalization_fails(legacy_adapter):
    events = iter([
        SSEEvent(
            data={"choices": [{"index": 0, "delta": {"content": "not JSON"}}]},
            event=None,
        ),
    ])
    chunks = []
    deltas = []
    done = []

    with (
        patch.object(OpenAISyncClient, "stream", return_value=events),
        pytest.raises(JSONSchemaError),
    ):
        list(legacy_adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=16,
            json_schema={"type": "object"},
            on_chunk=chunks.append,
            on_delta=deltas.append,
            on_done=done.append,
        ))

    assert chunks == []
    assert deltas == []
    assert done == []
