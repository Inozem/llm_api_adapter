from unittest.mock import patch

import pytest

from src.llm_api_adapter.adapters.google_adapter import GoogleAdapter
from src.llm_api_adapter.errors.llm_api_error import LLMAPIError
from src.llm_api_adapter.llms.google.sync_client import GeminiSyncClient
from src.llm_api_adapter.llms.google.async_client import GeminiAsyncClient
from src.llm_api_adapter.models.messages.chat_message import (
    Messages,
    Prompt,
    UserMessage,
)
from src.llm_api_adapter.models.responses.chat_response import ChatResponse, Usage
from src.llm_api_adapter.llm_registry.llm_registry import Pricing
from src.llm_api_adapter.models.tools import ToolSpec
from src.llm_api_adapter.llms.streaming import SSEEvent
from src.llm_api_adapter.models.responses.reasoning_event import ReasoningEvent

@pytest.fixture
def adapter():
    return GoogleAdapter(
        api_key="test_api_key",
        model="gemini-3.1-pro-preview"
    )


@pytest.mark.unit
def test_google_adapter_and_clients_share_one_provider_policy(adapter):
    assert adapter.error_rules is GeminiSyncClient.error_rules
    assert GeminiSyncClient(api_key="test_api_key").error_rules is adapter.error_rules
    assert adapter._create_sync_client().error_rules is adapter.error_rules
    assert adapter._create_async_client().error_rules is adapter.error_rules
    assert GeminiAsyncClient(api_key="test_api_key").error_rules is adapter.error_rules

@pytest.mark.parametrize("temperature,max_tokens,top_p,valid", [
    (1.0, 256, 1.0, True),
    (-0.1, 256, 1.0, False),
    (2.1, 256, 1.0, False),
    (0.0, 256, 1.0, True),
    (1.0, 256, -0.1, False),
    (1.0, 256, 1.1, False),
])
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
    method = "chat_completion"
    with patch.object(
        GeminiSyncClient, method, side_effect=LLMAPIError("API error")
    ), patch.object(adapter, "handle_error") as mock_handle_error:
        adapter.chat(messages)
        mock_handle_error.assert_called_once()

@pytest.mark.unit
def test_chat_handles_generic_exception(adapter):
    messages = [Prompt("system prompt"), UserMessage("hello")]
    method = "chat_completion"
    with patch.object(
        GeminiSyncClient, method, side_effect=Exception("Generic error")
    ), patch.object(adapter, "handle_error") as mock_handle_error:
        adapter.chat(messages)
        mock_handle_error.assert_called_once()

@pytest.mark.unit
def test_pricing_is_applied_when_present(adapter):
    adapter.pricing = Pricing.from_dict(
        [{"up_to_prompt_tokens": None, "input_per_1m": 1_000, "output_per_1m": 2_000}],
        currency="USD",
    )
    fake_response = {"some": "google response"}
    fake_chat_response = ChatResponse(usage=Usage(10, 20, 30))
    patch_chat_completion = patch.object(
        GeminiSyncClient, "chat_completion", return_value=fake_response
    )
    patch_from_google_response = patch.object(
        ChatResponse, "from_google_response", return_value=fake_chat_response
    )
    patch_apply_pricing = patch.object(ChatResponse, "apply_pricing")
    with (
        patch_chat_completion as mock_client,
        patch_from_google_response as mock_from,
        patch_apply_pricing as mock_apply
    ):
        result = adapter.chat([
            UserMessage("hi")
        ], max_tokens=10)
    mock_client.assert_called_once()
    mock_from.assert_called_once_with(fake_response)
    mock_apply.assert_called_once_with(
        price_input_per_token=adapter.pricing.tiers[0].in_per_token,
        price_output_per_token=adapter.pricing.tiers[0].out_per_token,
        currency=adapter.pricing.currency,
    )
    assert result is fake_chat_response


@pytest.mark.unit
def test_chat_extracts_provider_reported_automatic_cache_read_usage(adapter):
    response = {
        "modelVersion": "gemini-3.1-pro-preview",
        "candidates": [{
            "content": {"parts": [{"text": "cached"}]},
            "finishReason": "STOP",
        }],
        "usageMetadata": {
            "promptTokenCount": 15,
            "candidatesTokenCount": 2,
            "totalTokenCount": 17,
            "cachedContentTokenCount": 4,
        },
    }

    with patch.object(GeminiSyncClient, "chat_completion", return_value=response):
        result = adapter.chat([UserMessage("hi")])

    assert result.usage.input_tokens == 15
    assert result.usage.cached_tokens == 4


@pytest.mark.unit
def test_chat_exposes_completed_google_usage_and_cost(adapter):
    adapter.pricing = Pricing.from_dict(
        [{"up_to_prompt_tokens": None, "input_per_1m": 1_000, "output_per_1m": 2_000}],
        currency="USD",
    )
    response = {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 1,
            "totalTokenCount": 25,
        },
    }

    with patch.object(GeminiSyncClient, "chat_completion", return_value=response):
        result = adapter.chat([UserMessage("hi")])

    assert result.usage == Usage(
        input_tokens=20,
        output_tokens=1,
        total_tokens=25,
        cached_tokens=0,
    )
    assert result.cost_input == pytest.approx(0.02)
    assert result.cost_output == pytest.approx(0.002)
    assert result.cost_total == pytest.approx(0.022)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reported_value", "expected_value"),
    ((0, 0), (-1, None), (True, None), (1.5, None), ("4", None)),
)
def test_google_payload_parser_accepts_only_confirmed_cache_token_counts(
    adapter,
    reported_value,
    expected_value,
):
    response = {
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": 0,
            "totalTokenCount": 12,
            "cachedContentTokenCount": reported_value,
        },
        "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
    }

    chat_response = adapter._parse_chat_response(
        response,
        capture_reasoning=False,
    )

    assert chat_response.usage.cached_tokens == expected_value
    assert chat_response.usage.cache_write_tokens is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("thoughts", "cached", "expected_output", "expected_cached"),
    [
        pytest.param("omitted", "omitted", 1, 0, id="omitted-counts-equal-zero"),
        pytest.param(0, 0, 1, 0, id="explicit-zero-counts"),
        pytest.param(2, 4, 3, 4, id="positive-thoughts-and-cache"),
        pytest.param(None, None, None, None, id="explicit-null-counts-remain-unknown"),
        pytest.param(True, True, None, None, id="invalid-bool-counts-remain-unknown"),
        pytest.param(-1, -1, None, None, id="invalid-negative-counts-remain-unknown"),
        pytest.param(1.5, 1.5, None, None, id="invalid-fractional-counts-remain-unknown"),
    ],
)
def test_google_completed_usage_distinguishes_omitted_zero_and_invalid_counts(
    adapter,
    thoughts,
    cached,
    expected_output,
    expected_cached,
):
    usage_metadata = {
        "promptTokenCount": 20,
        "candidatesTokenCount": 1,
        "totalTokenCount": 21 if thoughts in ("omitted", 0, None, True, -1, 1.5) else 23,
    }
    if thoughts != "omitted":
        usage_metadata["thoughtsTokenCount"] = thoughts
    if cached != "omitted":
        usage_metadata["cachedContentTokenCount"] = cached
    response = {
        "usageMetadata": usage_metadata,
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
    }

    chat_response = adapter._parse_chat_response(response, capture_reasoning=False)

    assert chat_response.usage.output_tokens == expected_output
    assert chat_response.usage.cached_tokens == expected_cached


@pytest.mark.unit
@pytest.mark.parametrize(
    "usage_metadata",
    [
        pytest.param({}, id="empty"),
        pytest.param({"promptTokenCount": 20, "candidatesTokenCount": 1}, id="incomplete"),
        pytest.param({"promptTokenCount": True, "candidatesTokenCount": 1, "totalTokenCount": 21}, id="invalid-prompt"),
        pytest.param({"promptTokenCount": 20, "candidatesTokenCount": -1, "totalTokenCount": 21}, id="invalid-candidates"),
        pytest.param({"promptTokenCount": 20, "candidatesTokenCount": 1, "totalTokenCount": 21.5}, id="invalid-total"),
    ],
)
def test_google_omitted_counts_stay_unknown_without_valid_base_counters(adapter, usage_metadata):
    response = {
        "usageMetadata": usage_metadata,
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
    }

    chat_response = adapter._parse_chat_response(response, capture_reasoning=False)

    assert chat_response.usage.output_tokens is None
    assert chat_response.usage.cached_tokens is None


@pytest.mark.unit
def test_google_omitted_cache_count_defaults_to_zero_in_valid_completed_context(adapter):
    response = {
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 1,
            "thoughtsTokenCount": 0,
            "totalTokenCount": 21,
        },
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
    }

    chat_response = adapter._parse_chat_response(response, capture_reasoning=False)

    assert chat_response.usage.output_tokens == 1
    assert chat_response.usage.cached_tokens == 0


@pytest.mark.unit
def test_google_cache_read_above_inclusive_prompt_input_is_unavailable(adapter):
    response = {
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 1,
            "thoughtsTokenCount": 0,
            "totalTokenCount": 21,
            "cachedContentTokenCount": 21,
        },
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
    }

    chat_response = adapter._parse_chat_response(response, capture_reasoning=False)

    assert chat_response.usage.input_tokens == 20
    assert chat_response.usage.output_tokens == 1
    assert chat_response.usage.cached_tokens is None
    chat_response.apply_pricing(
        price_input_per_token=0.75 / 1_000_000,
        price_output_per_token=3.75 / 1_000_000,
        currency="USD",
        price_cache_read_per_token=0.075 / 1_000_000,
    )
    assert chat_response.cost_input is None
    assert chat_response.cost_output == pytest.approx(3.75 / 1_000_000)
    assert chat_response.cost_total is None


@pytest.mark.unit
def test_chat_includes_system_instruction_in_payload(adapter):
    from src.llm_api_adapter.models.messages.chat_message import Prompt, UserMessage
    messages = [Prompt("system prompt"), UserMessage("hello")]
    fake_response = {"some": "google response"}
    with patch.object(GeminiSyncClient, "chat_completion", return_value=fake_response) as mock_client, \
         patch.object(ChatResponse, "from_google_response", return_value=ChatResponse()):
        adapter.chat(messages, max_tokens=5)
    kwargs = mock_client.call_args[1]
    assert "contents" in kwargs
    assert "system_instruction" in kwargs
    assert isinstance(kwargs["system_instruction"], dict)

@pytest.mark.unit
def test_chat_adds_thinking_config_when_reasoning_level_set(adapter):
    from src.llm_api_adapter.models.messages.chat_message import UserMessage
    fake_response = {"some": "google response"}
    with patch.object(GeminiSyncClient, "chat_completion", return_value=fake_response) as mock_client, \
         patch.object(ChatResponse, "from_google_response", return_value=ChatResponse()):
        adapter.chat([UserMessage("hi")], reasoning_level="medium")
    kwargs = mock_client.call_args[1]
    assert "generationConfig" in kwargs
    gen_cfg = kwargs["generationConfig"]
    assert "thinkingConfig" in gen_cfg
    assert isinstance(gen_cfg["thinkingConfig"], dict)
    assert gen_cfg["thinkingConfig"]["thinkingLevel"] == "medium"
    assert gen_cfg["thinkingConfig"]["includeThoughts"] is False


@pytest.mark.unit
def test_google_thinking_config_keeps_budget_and_level_wire_fields_separate(adapter):
    from types import SimpleNamespace

    with patch.object(
        adapter,
        "_resolve_reasoning_level",
        return_value=SimpleNamespace(provider_value=1024),
    ) as resolver:
        budget_config = adapter._build_generation_config(
            max_tokens=None,
            temperature=1.0,
            top_p=1.0,
            reasoning_level="medium",
            effective_schema=None,
            capture_reasoning=False,
        )

    assert budget_config["thinkingConfig"] == {
        "thinkingBudget": 1024,
        "includeThoughts": False,
    }
    resolver.assert_called_once_with("medium")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider_value", "capture_reasoning", "expected"),
    [
        (0, False, {"thinkingBudget": 0, "includeThoughts": False}),
        (None, False, None),
        (None, True, {"includeThoughts": True}),
        (object(), False, None),
        (object(), True, {"includeThoughts": True}),
    ],
)
def test_google_thinking_config_preserves_optional_and_unexpected_values(
    provider_value,
    capture_reasoning,
    expected,
):
    from src.llm_api_adapter.adapters.google.reasoning import build_thinking_config

    assert build_thinking_config(
        provider_value,
        capture_reasoning=capture_reasoning,
    ) == expected


@pytest.mark.unit
def test_google_generation_config_preserves_reasoning_method_dispatch(adapter):
    class OverriddenGoogleAdapter(GoogleAdapter):
        def _resolve_reasoning_level(self, reasoning_level):
            raise AssertionError("resolver should not run for this override")

        def _build_thinking_config(self, *, reasoning_level, capture_reasoning):
            self.thinking_calls.append((reasoning_level, capture_reasoning))
            return {"includeThoughts": capture_reasoning, "custom": True}

    overridden = OverriddenGoogleAdapter(api_key="test_api_key", model=adapter.model)
    overridden.thinking_calls = []

    config = overridden._build_generation_config(
        max_tokens=None,
        temperature=1.0,
        top_p=1.0,
        reasoning_level="high",
        effective_schema=None,
        capture_reasoning=True,
    )

    assert config["thinkingConfig"] == {"includeThoughts": True, "custom": True}
    assert overridden.thinking_calls == [("high", True)]


@pytest.mark.unit
def test_chat_captures_google_thought_summaries_when_opted_in(adapter):
    fake_response = {
        "modelVersion": "gemini-3.1-pro-preview",
        "candidates": [{
            "content": {
                "parts": [
                    {"text": "Plan", "thought": True},
                    {"text": "Answer"},
                ]
            }
        }],
    }

    with patch.object(
        GeminiSyncClient,
        "chat_completion",
        return_value=fake_response,
    ) as mock_client:
        response = adapter.chat(
            [UserMessage("hi")],
            capture_reasoning=True,
        )

    thinking_config = mock_client.call_args.kwargs["generationConfig"][
        "thinkingConfig"
    ]
    assert thinking_config == {"includeThoughts": True}
    assert response.content == "Answer"
    assert response.reasoning_events == [
        ReasoningEvent("Plan", "summary", 0, 0.0, 0.0),
    ]

# ---------------------------
# json_schema
# ---------------------------

@pytest.mark.unit
def test_chat_passes_json_schema_in_generation_config(adapter):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    fake_response = {"some": "google response"}
    fake_chat_response = ChatResponse(content='{"name": "test"}')

    with (
        patch.object(GeminiSyncClient, "chat_completion", return_value=fake_response) as mock_client,
        patch.object(ChatResponse, "from_google_response", return_value=fake_chat_response),
    ):
        result = adapter.chat([UserMessage("hi")], json_schema=schema)

    kwargs = mock_client.call_args[1]
    gen_cfg = kwargs["generationConfig"]
    assert gen_cfg["responseMimeType"] == "application/json"
    assert "responseSchema" not in gen_cfg
    assert "responseJsonSchema" in gen_cfg
    assert result.parsed_json == {"name": "test"}


@pytest.mark.unit
def test_to_google_schema_preserves_semantics_and_removes_metadata(adapter):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
        "$schema": "http://json-schema.org/draft-07/schema#",
    }
    result = adapter._to_google_schema(schema)
    assert result["additionalProperties"] is False
    assert "$schema" not in result
    assert result["type"] == "object"
    assert result["properties"]["name"]["type"] == "string"
    assert GoogleAdapter._to_google_schema(self=adapter, schema=schema) == result
    assert adapter._convert_core_schema_to_google(result) == result
    assert GoogleAdapter._convert_core_schema_to_google(
        self=adapter,
        schema=result,
    ) == result


@pytest.mark.unit
@pytest.mark.parametrize(
    "builder_name",
    ["_build_chat_params", "_build_stream_payload"],
)
def test_google_payload_builders_dispatch_to_adapter_overrides(adapter, builder_name):
    class OverriddenGoogleAdapter(GoogleAdapter):
        def _to_google_function_declaration(self, tool):
            return {"name": f"override_{tool.name}"}

        def _to_google_tool_config(self, tool_choice):
            self.seen_tool_choices.append(tool_choice)
            return {"functionCallingConfig": {"mode": "OVERRIDDEN"}}

        def _to_google_schema(self, schema):
            return {"type": "OVERRIDDEN"}

    overridden = OverriddenGoogleAdapter(api_key="test_api_key", model=adapter.model)
    overridden.seen_tool_choices = []
    builder = getattr(overridden, builder_name)
    common = {
        "normalized_messages": Messages([UserMessage("hi")]),
        "max_tokens": None,
        "temperature": 1.0,
        "top_p": 1.0,
        "reasoning_level": None,
        "tools": [ToolSpec(name="lookup", json_schema={"type": "object"})],
        "normalized_tool_choice": None,
        "effective_schema": None,
        "capture_reasoning": False,
    }
    if builder_name == "_build_chat_params":
        common["timeout_s"] = None

    payload = builder(**common)

    assert payload["tools"] == [
        {"functionDeclarations": [{"name": "override_lookup"}]}
    ]
    assert payload["toolConfig"] == {
        "functionCallingConfig": {"mode": "OVERRIDDEN"}
    }
    assert overridden.seen_tool_choices == [None]
    tool = ToolSpec(name="lookup", json_schema={"type": "object"})
    assert GoogleAdapter._to_google_function_declaration(
        self=overridden,
        tool=tool,
    ) == {
        "name": "lookup",
        "parametersJsonSchema": {"type": "object"},
    }
    expected_choice = {"functionCallingConfig": {"mode": "ANY"}}
    assert adapter._to_google_tool_config(tool_choice="any") == expected_choice
    assert GoogleAdapter._to_google_tool_config(
        self=adapter,
        tool_choice="any",
    ) == expected_choice

    common["tools"] = []
    common["effective_schema"] = {"type": "object"}
    payload = builder(**common)
    assert "tools" not in payload
    assert payload["generationConfig"]["responseJsonSchema"] == {
        "type": "OVERRIDDEN"
    }
    assert overridden.seen_tool_choices == [None, None]


@pytest.mark.unit
def test_google_schema_conversion_dispatches_recursively_and_uses_receiver_metadata(
    adapter,
):
    class TrackingGoogleAdapter(GoogleAdapter):
        _GOOGLE_SCHEMA_METADATA_TO_REMOVE = frozenset({"$schema", "$id", "description"})

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.visited_schema_nodes = 0

        def _convert_core_schema_to_google(self, schema):
            self.visited_schema_nodes += 1
            return super()._convert_core_schema_to_google(schema)

    overridden = TrackingGoogleAdapter(api_key="test_api_key", model=adapter.model)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "$schema": "ignored",
        "description": "removed by receiver metadata",
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "string", "$id": "removed recursively"},
            }
        },
    }

    result = overridden._build_generation_config(
        max_tokens=None,
        temperature=1.0,
        top_p=1.0,
        reasoning_level=None,
        effective_schema=schema,
        capture_reasoning=False,
    )

    assert result["responseJsonSchema"] == {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {"type": "array", "items": {"type": "string"}}
        },
    }
    assert overridden.visited_schema_nodes == 3


@pytest.mark.unit
def test_chat_omits_json_schema_fields_when_not_provided(adapter):
    fake_response = {"some": "google response"}
    fake_chat_response = ChatResponse(content="plain text")

    with (
        patch.object(GeminiSyncClient, "chat_completion", return_value=fake_response) as mock_client,
        patch.object(ChatResponse, "from_google_response", return_value=fake_chat_response),
    ):
        adapter.chat([UserMessage("hi")])

    kwargs = mock_client.call_args[1]
    gen_cfg = kwargs["generationConfig"]
    assert "responseMimeType" not in gen_cfg
    assert "responseSchema" not in gen_cfg
    assert "responseJsonSchema" not in gen_cfg


@pytest.mark.unit
def test_stream_chat_normalizes_chunks_excludes_thoughts_and_finalizes(adapter):
    events = iter([
        SSEEvent(data={
            "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
        }, event=None),
        SSEEvent(data={
            "candidates": [{"content": {"parts": [{"text": "secret", "thought": True}]}}],
        }, event=None),
        SSEEvent(data={
            "candidates": [{
                "content": {"parts": [
                    {"text": "!"},
                    {"functionCall": {"name": "get_weather", "args": {"city": "Tel Aviv"}}},
                ]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {
                "promptTokenCount": 3,
                "candidatesTokenCount": 2,
                "totalTokenCount": 5,
            },
        }, event=None),
    ])
    done = []
    tool_calls = []
    callbacks = []
    tool = ToolSpec(name="get_weather", json_schema={"type": "object"})

    with patch.object(GeminiSyncClient, "stream", return_value=events) as mock_stream:
        assert list(adapter.stream_chat(
            [UserMessage("hi")],
            tools=[tool],
            on_delta=lambda delta: callbacks.append(("delta", delta)),
            on_tool_call=lambda call: (callbacks.append(("tool", call)), tool_calls.append(call)),
            on_done=lambda response: (callbacks.append(("done", response)), done.append(response)),
        )) == ["Hello", "!"]

    assert [kind for kind, _ in callbacks] == ["delta", "delta", "tool", "done"]
    assert mock_stream.call_args.kwargs["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert done[0].content == "Hello!"
    assert done[0].finish_reason == "STOP"
    assert done[0].usage.total_tokens == 5
    assert tool_calls[0].name == "get_weather"
    assert tool_calls[0].arguments == {"city": "Tel Aviv"}


@pytest.mark.unit
def test_stream_chat_captures_google_thought_summaries_separately(adapter):
    events = iter([
        SSEEvent(data={
            "candidates": [{
                "content": {"parts": [{"text": "Plan", "thought": True}]}
            }],
        }, event=None),
        SSEEvent(data={
            "candidates": [{
                "content": {"parts": [{"text": "Answer"}]}
            }],
        }, event=None),
        SSEEvent(data={
            "candidates": [{
                "content": {"parts": [{"text": "Details", "thought": True}]},
                "finishReason": "STOP",
            }],
        }, event=None),
    ])
    reasoning = []
    done = []

    with patch.object(GeminiSyncClient, "stream", return_value=events) as mock_stream:
        output = list(adapter.stream_chat(
            [UserMessage("hi")],
            capture_reasoning=True,
            on_reasoning=reasoning.append,
            on_done=done.append,
        ))

    assert output == ["Answer"]
    assert [event.text for event in reasoning] == ["Plan", "Details"]
    assert done[0].content == "Answer"
    assert done[0].reasoning_events == reasoning
    thinking_config = mock_stream.call_args.kwargs["generationConfig"][
        "thinkingConfig"
    ]
    assert thinking_config == {"includeThoughts": True}


@pytest.mark.unit
def test_stream_chat_attaches_usage_with_thought_tokens_to_buffered_chunk(adapter):
    events = iter([
        SSEEvent(data={
            "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
        }, event=None),
        SSEEvent(data={
            "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 2,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 4,
                "totalTokenCount": 9,
                "cachedContentTokenCount": 1,
            },
        }, event=None),
    ])
    chunks = []
    done = []

    with patch.object(GeminiSyncClient, "stream", return_value=events):
        output = list(adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=10,
            on_chunk=chunks.append,
            on_done=done.append,
        ))

    assert output == ["Hello"]
    expected_usage = Usage(
        input_tokens=2,
        output_tokens=7,
        total_tokens=9,
        cached_tokens=1,
    )
    assert chunks[0].usage == expected_usage
    assert chunks[0].output_tokens_delta == 7
    assert done[0].usage == expected_usage


@pytest.mark.unit
def test_stream_chat_keeps_intermediate_usage_distinct_from_final_defaults(adapter):
    events = iter([
        SSEEvent(data={
            "candidates": [{
                "content": {"parts": [{"text": "a"}]},
            }],
            "usageMetadata": {
                "promptTokenCount": 2,
                "candidatesTokenCount": 1,
                "totalTokenCount": 3,
            },
        }, event=None),
        SSEEvent(data={
            "candidates": [{
                "content": {"parts": []},
                "finishReason": "STOP",
            }],
        }, event=None),
    ])
    chunks = []
    done = []

    with patch.object(GeminiSyncClient, "stream", return_value=events):
        output = list(adapter.stream_chat(
            [UserMessage("hi")],
            buffer_chars=1,
            on_chunk=chunks.append,
            on_done=done.append,
        ))

    assert output == ["a"]
    assert chunks[0].usage == Usage(
        input_tokens=2,
        output_tokens=None,
        total_tokens=3,
        cached_tokens=None,
    )
    assert done[0].usage == Usage(
        input_tokens=2,
        output_tokens=1,
        total_tokens=3,
        cached_tokens=0,
    )


@pytest.mark.unit
def test_stream_chat_exposes_merged_completed_usage_and_cost(adapter):
    adapter.pricing = Pricing.from_dict(
        [{"up_to_prompt_tokens": None, "input_per_1m": 1_000, "output_per_1m": 2_000}],
        currency="USD",
    )
    events = iter([
        SSEEvent(data={
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 1,
                "thoughtsTokenCount": 2,
                "totalTokenCount": 23,
                "cachedContentTokenCount": 3,
            },
        }, event=None),
        SSEEvent(data={
            "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 21,
                "totalTokenCount": 40,
                "cachedContentTokenCount": None,
            },
        }, event=None),
    ])
    done = []

    with patch.object(GeminiSyncClient, "stream", return_value=events):
        output = list(adapter.stream_chat([UserMessage("hi")], on_done=done.append))

    assert output == ["ok"]
    assert len(done) == 1
    assert done[0].usage == Usage(
        input_tokens=21,
        output_tokens=3,
        total_tokens=40,
        cached_tokens=None,
    )
    assert done[0].cost_input == pytest.approx(0.021)
    assert done[0].cost_output == pytest.approx(0.006)
    assert done[0].cost_total == pytest.approx(0.027)


@pytest.mark.unit
def test_stream_chat_usage_only_response_calls_done_without_text(adapter):
    done = []
    events = iter([
        SSEEvent(data={
            "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 1,
                "totalTokenCount": 21,
            },
        }, event=None),
    ])

    with patch.object(GeminiSyncClient, "stream", return_value=events):
        output = list(adapter.stream_chat([UserMessage("hi")], on_done=done.append))

    assert output == []
    assert len(done) == 1
    assert done[0].content is None
    assert done[0].usage == Usage(
        input_tokens=20,
        output_tokens=1,
        total_tokens=21,
        cached_tokens=0,
    )


@pytest.mark.unit
def test_stream_chat_interruption_closes_provider_iterator_without_done(adapter):
    class ClosingIterator:
        def __init__(self):
            self.events = iter([
                SSEEvent(data={
                    "candidates": [{"content": {"parts": [{"text": "first"}]}}],
                }, event=None),
                SSEEvent(data={
                    "candidates": [{"content": {"parts": [{"text": "second"}]}}],
                }, event=None),
            ])
            self.close_calls = 0

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.events)

        def close(self):
            self.close_calls += 1

    events = ClosingIterator()
    done = []
    with patch.object(GeminiSyncClient, "stream", return_value=events):
        stream = adapter.stream_chat([UserMessage("hi")], on_done=done.append)
        assert next(stream) == "first"
        stream.close()

    assert events.close_calls == 1
    assert done == []


@pytest.mark.unit
def test_stream_chat_buffers_text_and_orders_chunk_callbacks(adapter):
    events = iter([
        SSEEvent(data={
            "candidates": [{"content": {"parts": [{"text": "He"}]}}],
        }, event=None),
        SSEEvent(data={
            "candidates": [{"content": {"parts": [{"text": "llo"}]}}],
        }, event=None),
        SSEEvent(data={
            "candidates": [{
                "content": {"parts": [{"text": "!"}]},
                "finishReason": "STOP",
            }],
        }, event=None),
    ])
    order = []
    yielded = []

    with patch.object(GeminiSyncClient, "stream", return_value=events):
        for text in adapter.stream_chat(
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
