from dataclasses import FrozenInstanceError, asdict
import json

import pytest

from src.llm_api_adapter.errors.llm_api_error import (
    InvalidToolArgumentsError,
    LLMAPIError,
)
from src.llm_api_adapter.adapters.openai.streaming import _OpenAIStreamingMixin
from src.llm_api_adapter.models.responses.chat_response import (
    ChatResponse,
    CostLineItem,
    Usage,
)
from src.llm_api_adapter.models.responses.reasoning_event import ReasoningEvent
from src.llm_api_adapter.models.tools import ToolCall


@pytest.mark.unit
def test_from_openai_response():
    api_response = {
        "model": "gpt-4o",
        "id": "response123",
        "created": 1234567890,
        "usage": {
            "prompt_tokens": 30,
            "completion_tokens": 70,
            "total_tokens": 100,
        },
        "choices": [
            {
                "message": {"content": "Hello from OpenAI!"},
                "finish_reason": "stop",
            }
        ],
    }
    response = ChatResponse.from_openai_response(api_response)
    assert response.model == "gpt-4o"
    assert response.response_id == "response123"
    assert response.timestamp == 1234567890
    assert response.usage.input_tokens == 30
    assert response.usage.output_tokens == 70
    assert response.usage.total_tokens == 100
    assert response.content == "Hello from OpenAI!"
    assert response.tool_calls is None
    assert response.finish_reason == "stop"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("api_variant", "input_field", "output_field"),
    [
        ("chat_completions", "prompt_tokens", "completion_tokens"),
        ("responses", "input_tokens", "output_tokens"),
    ],
)
def test_openai_direct_factory_keeps_raw_usage_while_stream_snapshot_validates(
    api_variant, input_field, output_field
):
    raw_usage = {
        input_field: True,
        output_field: 0,
        "total_tokens": -1,
    }
    if api_variant == "chat_completions":
        response = ChatResponse.from_openai_response(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": raw_usage,
            }
        )
    else:
        response = ChatResponse.from_openai_responses_response(
            {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": raw_usage,
            }
        )
    snapshot = _OpenAIStreamingMixin._normalize_stream_usage(
        raw_usage,
        input_field=input_field,
        output_field=output_field,
    )

    assert response.usage.input_tokens is True
    assert (
        response.usage.input_tokens,
        response.usage.output_tokens,
        response.usage.total_tokens,
        response.usage.cached_tokens,
        response.usage.cache_write_tokens,
    ) == (True, 0, -1, None, None)
    assert snapshot is not None
    assert (
        snapshot.input_tokens,
        snapshot.output_tokens,
        snapshot.total_tokens,
        snapshot.cached_tokens,
        snapshot.cache_write_tokens,
    ) == (None, 0, None, None, None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parser", "api_response"),
    [
        (
            ChatResponse.from_openai_response,
            {
                "model": "gpt-4o",
                "choices": [{"message": {"content": "Hello"}}],
            },
        ),
        (
            ChatResponse.from_openai_responses_response,
            {
                "model": "gpt-5",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Hello"}],
                    }
                ],
            },
        ),
        (
            ChatResponse.from_anthropic_response,
            {
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "Hello"}],
            },
        ),
        (
            ChatResponse.from_google_response,
            {
                "modelVersion": "gemini-2.5-pro",
                "candidates": [
                    {"content": {"parts": [{"text": "Hello"}]}}
                ],
            },
        ),
    ],
)
def test_provider_response_without_usage_leaves_usage_unset(parser, api_response):
    response = parser(api_response)

    assert response.usage is None


@pytest.mark.unit
def test_from_openai_response_parses_tool_calls_json_string():
    api_response = {
        "model": "gpt-4o",
        "id": "resp_1",
        "created": 111,
        "usage": {},
        "choices": [
            {
                "message": {
                    "content": "tool time",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "arguments": '{"city":"Tel Aviv"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    response = ChatResponse.from_openai_response(api_response)
    assert response.content == "tool time"
    assert response.tool_calls == [
        ToolCall(
            name="weather",
            arguments={"city": "Tel Aviv"},
            call_id="call_1",
        )
    ]
    assert response.finish_reason == "tool_calls"


@pytest.mark.unit
def test_from_openai_response_parses_tool_calls_dict_arguments():
    api_response = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "weather",
                                "arguments": {"city": "Haifa"},
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }

    response = ChatResponse.from_openai_response(api_response)
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={"city": "Haifa"}, call_id="call_1")
    ]


@pytest.mark.unit
def test_from_openai_response_parses_tool_calls_non_str_non_dict_arguments_as_empty_dict():
    api_response = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "weather",
                                "arguments": 123,
                            },
                        }
                    ]
                }
            }
        ]
    }

    response = ChatResponse.from_openai_response(api_response)
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={}, call_id="call_1")
    ]


@pytest.mark.unit
def test_from_openai_response_invalid_tool_arguments_raise():
    api_response = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "weather",
                                "arguments": "{bad json}",
                            },
                        }
                    ]
                }
            }
        ]
    }

    with pytest.raises(
        InvalidToolArgumentsError,
        match="OpenAI tool arguments JSON parse failed",
    ):
        ChatResponse.from_openai_response(api_response)


@pytest.mark.unit
def test_from_openai_response_legacy_function_call_parses_json_string():
    api_response = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "function_call": {
                        "name": "weather",
                        "arguments": '{"city":"Jerusalem"}',
                    },
                },
                "finish_reason": "function_call",
            }
        ]
    }

    response = ChatResponse.from_openai_response(api_response)
    assert response.tool_calls == [
        ToolCall(
            name="weather",
            arguments={"city": "Jerusalem"},
            call_id=None,
        )
    ]
    assert response.finish_reason == "function_call"


@pytest.mark.unit
def test_from_openai_response_legacy_function_call_parses_dict_arguments():
    api_response = {
        "choices": [
            {
                "message": {
                    "function_call": {
                        "name": "weather",
                        "arguments": {"city": "Eilat"},
                    }
                }
            }
        ]
    }

    response = ChatResponse.from_openai_response(api_response)
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={"city": "Eilat"}, call_id=None)
    ]


@pytest.mark.unit
def test_from_openai_response_legacy_function_call_non_str_non_dict_arguments_become_empty_dict():
    api_response = {
        "choices": [
            {
                "message": {
                    "function_call": {
                        "name": "weather",
                        "arguments": 42,
                    }
                }
            }
        ]
    }

    response = ChatResponse.from_openai_response(api_response)
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={}, call_id=None)
    ]


@pytest.mark.unit
def test_from_openai_response_legacy_function_call_invalid_json_raises():
    api_response = {
        "choices": [
            {
                "message": {
                    "function_call": {
                        "name": "weather",
                        "arguments": "{bad json}",
                    }
                }
            }
        ]
    }

    with pytest.raises(
        InvalidToolArgumentsError,
        match="OpenAI function_call arguments JSON parse failed",
    ):
        ChatResponse.from_openai_response(api_response)


@pytest.mark.unit
def test_from_openai_response_warns_on_empty_content_and_no_tool_calls():
    api_response = {
        "choices": [
            {
                "message": {"content": "   "},
                "finish_reason": "length",
            }
        ]
    }

    with pytest.warns(UserWarning, match="OpenAI returned empty content"):
        response = ChatResponse.from_openai_response(api_response)

    assert response.tool_calls is None
    assert response.content == "   "


@pytest.mark.unit
def test_from_openai_response_handles_missing_choices():
    response = ChatResponse.from_openai_response({"usage": {}})
    assert response.usage.input_tokens is None
    assert response.usage.output_tokens is None
    assert response.usage.total_tokens is None
    assert response.content is None
    assert response.tool_calls is None
    assert response.finish_reason is None


@pytest.mark.unit
def test_usage_keeps_legacy_positional_fields_and_zero_defaults():
    usage = Usage(11, 12, 23, 13, 14)

    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (11, 12, 23)
    assert (usage.cached_tokens, usage.cache_write_tokens) == (13, 14)
    assert Usage().input_tokens == 0
    assert Usage().output_tokens == 0
    assert Usage().total_tokens == 0
    assert (Usage().cached_tokens, Usage().cache_write_tokens) == (None, None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parser", "api_response", "expected_input"),
    [
        (
            ChatResponse.from_openai_response,
            {"usage": {"prompt_tokens": 0}},
            0,
        ),
        (
            ChatResponse.from_openai_responses_response,
            {"usage": {"input_tokens": 7}},
            7,
        ),
        (
            ChatResponse.from_anthropic_response,
            {"usage": {"input_tokens": 7}},
            7,
        ),
        (
            ChatResponse.from_google_response,
            {"usageMetadata": {"promptTokenCount": 0}},
            0,
        ),
    ],
)
def test_provider_partial_usage_keeps_omitted_counts_unknown(
    parser,
    api_response,
    expected_input,
):
    response = parser(api_response)

    assert response.usage is not None
    assert response.usage.input_tokens == expected_input
    assert response.usage.output_tokens is None
    assert response.usage.total_tokens is None


@pytest.mark.unit
def test_anthropic_usage_derives_total_only_from_both_reported_components():
    response = ChatResponse.from_anthropic_response(
        {"usage": {"input_tokens": 0, "output_tokens": 0}}
    )

    assert response.usage.input_tokens == 0
    assert response.usage.output_tokens == 0
    assert response.usage.total_tokens == 0


@pytest.mark.unit
def test_openai_responses_factory_leaves_cache_wire_fields_for_provider_adapter():
    response = ChatResponse.from_openai_responses_response(
        {
            "usage": {
                "input_tokens": 15,
                "output_tokens": 2,
                "total_tokens": 17,
                "input_tokens_details": {
                    "cached_tokens": 4,
                    "cache_write_tokens": 3,
                },
            }
        }
    )

    assert response.usage.input_tokens == 15
    assert response.usage.cached_tokens is None
    assert response.usage.cache_write_tokens is None


@pytest.mark.unit
def test_openai_chat_factory_leaves_cache_wire_fields_for_provider_adapter():
    response = ChatResponse.from_openai_response(
        {
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 2,
                "total_tokens": 17,
                "prompt_tokens_details": {
                    "cached_tokens": 4,
                    "cache_write_tokens": 3,
                },
            }
        }
    )

    assert response.usage.input_tokens == 15
    assert response.usage.cached_tokens is None
    assert response.usage.cache_write_tokens is None


@pytest.mark.unit
def test_google_factory_leaves_cache_wire_fields_for_provider_adapter():
    response = ChatResponse.from_google_response(
        {
            "usageMetadata": {
                "promptTokenCount": 15,
                "candidatesTokenCount": 2,
                "totalTokenCount": 17,
                "cachedContentTokenCount": 4,
            }
        }
    )

    assert response.usage.input_tokens == 15
    assert response.usage.cached_tokens is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parser", "api_response", "_expected_write"),
    [
        (
            ChatResponse.from_openai_response,
            {
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "prompt_tokens_details": {
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                    },
                },
                "choices": [{"message": {"content": "ok"}}],
            },
            0,
        ),
        (
            ChatResponse.from_openai_responses_response,
            {
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "input_tokens_details": {
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                    },
                },
                "output": [{
                    "type": "message",
                    "content": [{"type": "output_text", "text": "ok"}],
                }],
            },
            0,
        ),
        (
            ChatResponse.from_google_response,
            {
                "usageMetadata": {
                    "promptTokenCount": 0,
                    "candidatesTokenCount": 0,
                    "thoughtsTokenCount": 0,
                    "totalTokenCount": 0,
                    "cachedContentTokenCount": 0,
                },
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            },
            None,
        ),
    ],
)
def test_provider_neutral_factories_leave_cache_wire_fields_to_adapters(
    parser,
    api_response,
    _expected_write,
):
    usage = parser(api_response).usage

    assert usage.input_tokens == 0
    assert usage.cached_tokens is None
    assert usage.cache_write_tokens is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parser", "usage_field", "details_field", "cache_field"),
    [
        (
            ChatResponse.from_openai_response,
            "usage",
            "prompt_tokens_details",
            "cached_tokens",
        ),
        (
            ChatResponse.from_openai_responses_response,
            "usage",
            "input_tokens_details",
            "cached_tokens",
        ),
        (
            ChatResponse.from_openai_responses_response,
            "usage",
            "input_tokens_details",
            "cache_write_tokens",
        ),
        (
            ChatResponse.from_google_response,
            "usageMetadata",
            None,
            "cachedContentTokenCount",
        ),
    ],
)
@pytest.mark.parametrize("invalid_count", [-1, True, 1.5, "4"])
def test_provider_neutral_factories_leave_provider_cache_fields_unparsed(
    parser,
    usage_field,
    details_field,
    cache_field,
    invalid_count,
):
    details = {cache_field: invalid_count}
    usage = (
        {cache_field: invalid_count}
        if details_field is None
        else {details_field: details}
    )
    if usage_field == "usage":
        usage.update(
            {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "input_tokens": 10,
                "output_tokens": 2,
            }
        )
    else:
        usage.update(
            {
                "promptTokenCount": 10,
                "candidatesTokenCount": 2,
                "totalTokenCount": 12,
            }
        )
    response = parser({usage_field: usage})

    cache_attribute = (
        "cache_write_tokens" if cache_field == "cache_write_tokens" else "cached_tokens"
    )
    assert getattr(response.usage, cache_attribute) is None


@pytest.mark.unit
def test_google_usage_composes_output_only_from_reported_candidate_and_thought_counts():
    response = ChatResponse.from_google_response(
        {
            "usageMetadata": {
                "promptTokenCount": 3,
                "candidatesTokenCount": 0,
                "thoughtsTokenCount": 4,
                "totalTokenCount": 7,
            }
        }
    )

    assert response.usage.input_tokens == 3
    assert response.usage.output_tokens == 4
    assert response.usage.total_tokens == 7


@pytest.mark.unit
def test_google_completed_candidate_zero_keeps_thought_only_output():
    response = ChatResponse.from_google_response(
        {
            "usageMetadata": {
                "promptTokenCount": 3,
                "candidatesTokenCount": 0,
                "thoughtsTokenCount": 4,
                "totalTokenCount": 7,
            },
            "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
        }
    )

    assert response.usage.output_tokens == 4


@pytest.mark.unit
def test_google_usage_defaults_omitted_thought_count_to_zero_for_completed_usage():
    response = ChatResponse.from_google_response(
        {
            "usageMetadata": {
                "promptTokenCount": 8,
                "candidatesTokenCount": 2,
                "totalTokenCount": 10,
            },
            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        }
    )

    assert response.usage.input_tokens == 8
    assert response.usage.output_tokens == 2
    assert response.usage.total_tokens == 10


@pytest.mark.unit
@pytest.mark.parametrize(
    "usage_metadata",
    [
        pytest.param(None, id="null-usage"),
        pytest.param({}, id="empty-usage"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2}, id="missing-total"),
        pytest.param({"promptTokenCount": 8, "totalTokenCount": 10}, id="missing-candidates"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10, "thoughtsTokenCount": None}, id="null-thoughts"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10, "thoughtsTokenCount": True}, id="bool-thoughts"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10, "thoughtsTokenCount": -1}, id="negative-thoughts"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10, "thoughtsTokenCount": 1.5}, id="fractional-thoughts"),
        pytest.param({"promptTokenCount": None, "candidatesTokenCount": 2, "totalTokenCount": 10}, id="null-prompt-gates-default"),
        pytest.param({"promptTokenCount": True, "candidatesTokenCount": 2, "totalTokenCount": 10}, id="bool-prompt-gates-default"),
        pytest.param({"promptTokenCount": -1, "candidatesTokenCount": 2, "totalTokenCount": 10}, id="negative-prompt-gates-default"),
        pytest.param({"promptTokenCount": 1.5, "candidatesTokenCount": 2, "totalTokenCount": 10}, id="fractional-prompt-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": None, "totalTokenCount": 10}, id="null-candidates-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": True, "totalTokenCount": 10}, id="bool-candidates-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": -1, "totalTokenCount": 10}, id="negative-candidates-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 1.5, "totalTokenCount": 10}, id="fractional-candidates-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": None}, id="null-total-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": True}, id="bool-total-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": -1}, id="negative-total-gates-default"),
        pytest.param({"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 1.5}, id="fractional-total-gates-default"),
    ],
)
def test_google_usage_does_not_default_omitted_thoughts_outside_valid_context(usage_metadata):
    response = ChatResponse.from_google_response(
        {
            "usageMetadata": usage_metadata,
            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        }
    )

    if usage_metadata is None:
        assert response.usage is None
    else:
        assert response.usage.output_tokens is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "usage_metadata",
    [pytest.param("malformed", id="string"), pytest.param([], id="list")],
)
def test_google_non_mapping_usage_metadata_leaves_usage_unset(usage_metadata):
    response = ChatResponse.from_google_response({"usageMetadata": usage_metadata})

    assert response.usage is None


@pytest.mark.unit
def test_google_response_without_usage_metadata_leaves_usage_unset():
    response = ChatResponse.from_google_response({})

    assert response.usage is None


@pytest.mark.unit
def test_google_empty_usage_metadata_remains_distinct_from_missing_metadata():
    response = ChatResponse.from_google_response({"usageMetadata": {}})

    assert response.usage is not None
    assert response.usage.input_tokens is None
    assert response.usage.output_tokens is None
    assert response.usage.total_tokens is None


@pytest.mark.unit
def test_google_total_is_provider_authoritative_with_extra_usage_category():
    response = ChatResponse.from_google_response(
        {
            "usageMetadata": {
                "promptTokenCount": 8,
                "candidatesTokenCount": 2,
                "thoughtsTokenCount": 1,
                "toolUsePromptTokenCount": 5,
                "totalTokenCount": 20,
            },
            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        }
    )

    assert response.usage.input_tokens == 8
    assert response.usage.output_tokens == 3
    assert response.usage.total_tokens == 20


@pytest.mark.unit
def test_google_total_remains_provider_reported_when_inconsistent_with_components():
    response = ChatResponse.from_google_response(
        {
            "usageMetadata": {
                "promptTokenCount": 8,
                "candidatesTokenCount": 2,
                "thoughtsTokenCount": 1,
                "totalTokenCount": 5,
            }
        }
    )

    assert response.usage.input_tokens == 8
    assert response.usage.output_tokens == 3
    assert response.usage.total_tokens == 5


@pytest.mark.unit
@pytest.mark.parametrize(
    ("counter", "invalid_value", "expected_input", "expected_output", "expected_total"),
    [
        pytest.param("promptTokenCount", None, None, None, 10, id="null-prompt"),
        pytest.param("promptTokenCount", True, None, None, 10, id="bool-prompt"),
        pytest.param("promptTokenCount", -1, None, None, 10, id="negative-prompt"),
        pytest.param("promptTokenCount", 1.5, None, None, 10, id="fractional-prompt"),
        pytest.param("promptTokenCount", "8", None, None, 10, id="string-prompt"),
        pytest.param("candidatesTokenCount", None, 8, None, 10, id="null-candidates"),
        pytest.param("candidatesTokenCount", True, 8, None, 10, id="bool-candidates"),
        pytest.param("candidatesTokenCount", -1, 8, None, 10, id="negative-candidates"),
        pytest.param("candidatesTokenCount", 1.5, 8, None, 10, id="fractional-candidates"),
        pytest.param("candidatesTokenCount", "2", 8, None, 10, id="string-candidates"),
        pytest.param("totalTokenCount", None, 8, None, None, id="null-total"),
        pytest.param("totalTokenCount", True, 8, None, None, id="bool-total"),
        pytest.param("totalTokenCount", -1, 8, None, None, id="negative-total"),
        pytest.param("totalTokenCount", 1.5, 8, None, None, id="fractional-total"),
        pytest.param("totalTokenCount", "10", 8, None, None, id="string-total"),
    ],
)
def test_google_invalid_base_usage_counter_is_normalized_to_unknown(
    counter,
    invalid_value,
    expected_input,
    expected_output,
    expected_total,
):
    usage_metadata = {
        "promptTokenCount": 8,
        "candidatesTokenCount": 2,
        "totalTokenCount": 10,
    }
    usage_metadata[counter] = invalid_value

    response = ChatResponse.from_google_response({"usageMetadata": usage_metadata})

    assert response.usage.input_tokens == expected_input
    assert response.usage.output_tokens == expected_output
    assert response.usage.total_tokens == expected_total


@pytest.mark.unit
def test_from_openai_responses_response_parses_text_and_tool_calls():
    api_response = {
        "model": "gpt-5",
        "id": "resp_123",
        "created_at": 999,
        "status": "completed",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
        },
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "Hello"},
                    {"type": "text", "text": "World"},
                ],
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "weather",
                "arguments": '{"city":"Tel Aviv"}',
            },
        ],
    }

    response = ChatResponse.from_openai_responses_response(api_response)
    assert response.model == "gpt-5"
    assert response.response_id == "resp_123"
    assert response.timestamp == 999
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 20
    assert response.usage.total_tokens == 30
    assert response.content == "Hello\nWorld"
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={"city": "Tel Aviv"}, call_id="call_1")
    ]
    assert response.finish_reason == "completed"


@pytest.mark.unit
def test_from_openai_responses_response_parses_reasoning_only_when_opted_in():
    api_response = {
        "model": "gpt-5",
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
    }

    without_capture = ChatResponse.from_openai_responses_response(api_response)
    with_capture = ChatResponse.from_openai_responses_response(
        api_response,
        capture_reasoning=True,
    )

    assert without_capture.reasoning_events == []
    assert with_capture.reasoning_events == [
        ReasoningEvent("Plan", "summary", 0, 0.0, 0.0),
        ReasoningEvent("Details", "content", 1, 0.0, 0.0),
    ]
    assert with_capture.content == "Answer"


@pytest.mark.unit
def test_from_openai_responses_response_uses_id_when_call_id_missing():
    api_response = {
        "output": [
            {
                "type": "tool_call",
                "id": "item_1",
                "name": "weather",
                "arguments": {"city": "Ashdod"},
            }
        ]
    }

    response = ChatResponse.from_openai_responses_response(api_response)
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={"city": "Ashdod"}, call_id="item_1")
    ]


@pytest.mark.unit
def test_from_openai_responses_response_non_list_output_becomes_empty_and_warns():
    api_response = {
        "output": {"not": "a list"},
    }

    with pytest.warns(
        UserWarning,
        match="OpenAI Responses API returned empty content and no tool calls",
    ):
        response = ChatResponse.from_openai_responses_response(api_response)

    assert response.content is None
    assert response.tool_calls is None


@pytest.mark.unit
def test_from_openai_responses_response_skips_non_dict_items():
    api_response = {
        "output": [
            "bad-item",
            123,
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "ok"}],
            },
        ]
    }

    response = ChatResponse.from_openai_responses_response(api_response)
    assert response.content == "ok"
    assert response.tool_calls is None


@pytest.mark.unit
def test_from_openai_responses_response_skips_non_list_message_content():
    api_response = {
        "output": [
            {
                "type": "message",
                "content": "bad-content",
            }
        ]
    }

    with pytest.warns(
        UserWarning,
        match="OpenAI Responses API returned empty content and no tool calls",
    ):
        response = ChatResponse.from_openai_responses_response(api_response)

    assert response.content is None


@pytest.mark.unit
def test_from_openai_responses_response_skips_non_dict_content_items():
    api_response = {
        "output": [
            {
                "type": "message",
                "content": [
                    "bad",
                    {"type": "output_text", "text": "ok"},
                ],
            }
        ]
    }

    response = ChatResponse.from_openai_responses_response(api_response)
    assert response.content == "ok"


@pytest.mark.unit
def test_from_openai_responses_response_ignores_blank_text_chunks():
    api_response = {
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "   "},
                    {"type": "text", "text": "hello"},
                ],
            }
        ]
    }

    response = ChatResponse.from_openai_responses_response(api_response)
    assert response.content == "hello"


@pytest.mark.unit
def test_from_openai_responses_response_tool_arguments_non_str_non_dict_become_empty_dict():
    api_response = {
        "output": [
            {
                "type": "function_call",
                "name": "weather",
                "arguments": 123,
            }
        ]
    }

    response = ChatResponse.from_openai_responses_response(api_response)
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={}, call_id=None)
    ]


@pytest.mark.unit
def test_from_openai_responses_response_invalid_tool_arguments_raise():
    api_response = {
        "output": [
            {
                "type": "function_call",
                "name": "weather",
                "arguments": "{bad json}",
            }
        ]
    }

    with pytest.raises(
        InvalidToolArgumentsError,
        match="OpenAI responses tool arguments JSON parse failed",
    ):
        ChatResponse.from_openai_responses_response(api_response)


@pytest.mark.unit
def test_from_anthropic_response():
    api_response = {
        "usage": {"input_tokens": 30, "output_tokens": 70},
        "model": "claude-sonnet-4-5",
        "id": "anthropic123",
        "content": [{"type": "text", "text": "Hello from Anthropic!"}],
        "stop_reason": "end",
    }
    response = ChatResponse.from_anthropic_response(api_response)
    assert response.model == "claude-sonnet-4-5"
    assert response.response_id == "anthropic123"
    assert response.usage.input_tokens == 30
    assert response.usage.output_tokens == 70
    assert response.usage.total_tokens == 100
    assert response.content == "Hello from Anthropic!"
    assert response.tool_calls is None
    assert response.finish_reason == "end"


@pytest.mark.unit
def test_from_anthropic_response_captures_thinking_only_when_opted_in():
    api_response = {
        "model": "claude-sonnet-4-5",
        "content": [
            {
                "type": "thinking",
                "thinking": "Plan",
                "signature": "do-not-expose",
            },
            {"type": "redacted_thinking", "data": "do-not-expose"},
            {"type": "text", "text": "Answer"},
        ],
    }

    without_capture = ChatResponse.from_anthropic_response(api_response)
    with_capture = ChatResponse.from_anthropic_response(
        api_response,
        capture_reasoning=True,
    )

    assert without_capture.reasoning_events == []
    assert with_capture.reasoning_events == [
        ReasoningEvent("Plan", "summary", 0, 0.0, 0.0),
    ]
    assert with_capture.content == "Answer"


@pytest.mark.unit
def test_from_anthropic_response_parses_tool_use_blocks():
    api_response = {
        "usage": {"input_tokens": 5, "output_tokens": 7},
        "model": "claude-sonnet-4-5",
        "id": "a1",
        "content": [
            {"type": "text", "text": "first text"},
            {
                "type": "tool_use",
                "id": "tool_1",
                "name": "weather",
                "input": {"city": "TLV"},
            },
            {"type": "text", "text": "second text"},
        ],
        "stop_reason": "tool_use",
    }

    response = ChatResponse.from_anthropic_response(api_response)
    assert response.content == "first text"
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={"city": "TLV"}, call_id="tool_1")
    ]
    assert response.finish_reason == "tool_use"


@pytest.mark.unit
def test_from_anthropic_response_invalid_tool_input_raises():
    api_response = {
        "content": [
            {
                "type": "tool_use",
                "id": "tool_1",
                "name": "weather",
                "input": "bad",
            }
        ]
    }

    with pytest.raises(
        InvalidToolArgumentsError,
        match="Anthropic tool input must be dict",
    ):
        ChatResponse.from_anthropic_response(api_response)


@pytest.mark.unit
def test_from_google_response():
    api_response = {
        "modelVersion": "gemini-2.5-flash",
        "candidates": [
            {
                "content": {"parts": [{"text": "Hello from Google!"}]},
                "finishReason": "length",
            }
        ],
        "usageMetadata": {"totalTokenCount": 42},
    }
    response = ChatResponse.from_google_response(api_response)
    assert response.model == "gemini-2.5-flash"
    assert response.usage.total_tokens == 42
    assert response.content == "Hello from Google!"
    assert response.finish_reason == "length"


@pytest.mark.unit
def test_from_google_response_captures_thought_parts_only_when_opted_in():
    api_response = {
        "candidates": [{
            "content": {
                "parts": [
                    {"text": "Plan", "thought": True},
                    {"text": "Answer"},
                    {"text": "Details", "thought": True},
                ]
            }
        }],
    }

    without_capture = ChatResponse.from_google_response(api_response)
    with_capture = ChatResponse.from_google_response(
        api_response,
        capture_reasoning=True,
    )

    assert without_capture.content == "Answer"
    assert without_capture.reasoning_events == []
    assert with_capture.content == "Answer"
    assert with_capture.reasoning_events == [
        ReasoningEvent("Plan", "summary", 0, 0.0, 0.0),
        ReasoningEvent("Details", "summary", 1, 0.0, 0.0),
    ]


@pytest.mark.unit
def test_from_google_response_parses_usage_and_function_call():
    api_response = {
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 5,
            "totalTokenCount": 35,
        },
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": "Hello from Google!"},
                        {
                            "functionCall": {
                                "name": "weather",
                                "args": {"city": "Tel Aviv"},
                            }
                        },
                    ]
                },
            }
        ],
    }

    response = ChatResponse.from_google_response(api_response)
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 25
    assert response.usage.total_tokens == 35
    assert response.content == "Hello from Google!"
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={"city": "Tel Aviv"}, call_id="weather")
    ]
    assert response.finish_reason == "STOP"


@pytest.mark.unit
def test_from_google_response_preserves_function_call_id_and_thought_signature():
    response = ChatResponse.from_google_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "id": "google-call-1",
                                    "name": "weather",
                                    "args": {"city": "Tel Aviv"},
                                },
                                "thoughtSignature": "sig-1",
                            }
                        ]
                    }
                }
            ]
        }
    )

    assert response.tool_calls == [
        ToolCall(
            name="weather",
            arguments={"city": "Tel Aviv"},
            call_id="google-call-1",
            provider_data={
                "thoughtSignature": "sig-1",
                "googleFunctionCallIdPresent": True,
            },
        )
    ]


@pytest.mark.unit
def test_from_google_response_uses_function_call_alias():
    api_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "function_call": {
                                "name": "weather",
                                "arguments": {"city": "Beer Sheva"},
                            }
                        }
                    ]
                }
            }
        ]
    }

    response = ChatResponse.from_google_response(api_response)
    assert response.tool_calls == [
        ToolCall(
            name="weather",
            arguments={"city": "Beer Sheva"},
            call_id="weather",
        )
    ]


@pytest.mark.unit
def test_from_google_response_none_args_become_empty_dict():
    api_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "weather",
                                "args": None,
                            }
                        }
                    ]
                }
            }
        ]
    }

    response = ChatResponse.from_google_response(api_response)
    assert response.tool_calls == [
        ToolCall(name="weather", arguments={}, call_id="weather")
    ]


@pytest.mark.unit
def test_from_google_response_malformed_parts_raises():
    api_response = {
        "candidates": [
            {
                "content": {
                    "parts": "not-a-list",
                }
            }
        ]
    }

    with pytest.raises(LLMAPIError, match="Google API returned malformed response"):
        ChatResponse.from_google_response(api_response)


@pytest.mark.unit
def test_from_google_response_skips_non_dict_parts_and_uses_first_text_only():
    api_response = {
        "candidates": [
            {
                "finishReason": 123,
                "content": {
                    "parts": [
                        "bad",
                        {"text": "first"},
                        {"text": "second"},
                    ]
                },
            }
        ]
    }

    response = ChatResponse.from_google_response(api_response)
    assert response.content == "first"
    assert response.finish_reason == "123"


@pytest.mark.unit
def test_from_google_response_function_call_requires_non_empty_name():
    api_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "",
                                "args": {},
                            }
                        }
                    ]
                }
            }
        ]
    }

    with pytest.raises(
        InvalidToolArgumentsError,
        match="Google functionCall.name must be non-empty str",
    ):
        ChatResponse.from_google_response(api_response)


@pytest.mark.unit
def test_from_google_response_function_call_requires_dict_args():
    api_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "weather",
                                "args": "bad",
                            }
                        }
                    ]
                }
            }
        ]
    }

    with pytest.raises(
        InvalidToolArgumentsError,
        match="Google functionCall args must be dict",
    ):
        ChatResponse.from_google_response(api_response)


@pytest.mark.unit
def test_apply_pricing_sets_costs():
    response = ChatResponse(
        usage=Usage(input_tokens=100, output_tokens=50, total_tokens=150)
    )

    response.apply_pricing(
        price_input_per_token=0.001,
        price_output_per_token=0.002,
        currency="USD",
    )

    assert response.currency == "USD"
    assert response.cost_input == 0.1
    assert response.cost_output == 0.1
    assert response.cost_total == 0.2
    assert response.cost_breakdown is None


@pytest.mark.unit
def test_cost_line_item_is_immutable_and_serializes_its_computed_cost():
    item = CostLineItem(
        operation="ocr",
        model="mistral-ocr-4-1",
        unit="page",
        quantity=2,
        rate=0.004,
        currency="USD",
    )

    assert item == CostLineItem(
        operation="ocr",
        model="mistral-ocr-4-1",
        unit="page",
        quantity=2.0,
        rate=0.004,
        currency="USD",
    )
    assert asdict(item) == {
        "operation": "ocr",
        "model": "mistral-ocr-4-1",
        "unit": "page",
        "quantity": 2.0,
        "rate": 0.004,
        "currency": "USD",
        "cost": 0.008,
    }
    assert json.loads(json.dumps(asdict(item))) == asdict(item)
    response = ChatResponse(cost_breakdown=[item])
    assert response == ChatResponse(cost_breakdown=[item])
    assert asdict(response)["cost_breakdown"] == [asdict(item)]
    with pytest.raises(FrozenInstanceError):
        item.quantity = 3


@pytest.mark.unit
def test_apply_cost_breakdown_preserves_token_costs_and_sums_known_components():
    response = ChatResponse(
        usage=Usage(input_tokens=100, output_tokens=50, total_tokens=150)
    )
    response.apply_pricing(
        price_input_per_token=0.001,
        price_output_per_token=0.002,
        currency="USD",
    )
    ocr = CostLineItem(
        operation="ocr",
        model="mistral-ocr-4-1",
        unit="page",
        quantity=2,
        rate=0.004,
        currency="USD",
    )

    response.apply_cost_breakdown([ocr])

    assert response.cost_input == 0.1
    assert response.cost_output == 0.1
    assert response.cost_breakdown == [ocr]
    assert response.cost_total == pytest.approx(0.208)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cost_breakdown", "accounting_complete", "expected_total"),
    [
        (
            [
                CostLineItem(
                    operation="ocr",
                    model="mistral-ocr-4-1",
                    unit="page",
                    quantity=2,
                    rate=0,
                    currency="USD",
                )
            ],
            True,
            0.2,
        ),
        (
            [
                CostLineItem(
                    operation="ocr",
                    model="mistral-ocr-4-1",
                    unit="page",
                    quantity=2,
                    rate=0.004,
                    currency=None,
                )
            ],
            True,
            None,
        ),
        (
            [
                CostLineItem(
                    operation="ocr",
                    model="mistral-ocr-4-1",
                    unit="page",
                    quantity=2,
                    rate=0.004,
                    currency="EUR",
                )
            ],
            True,
            None,
        ),
        (
            [
                CostLineItem(
                    operation="ocr",
                    model="mistral-ocr-4-1",
                    unit="page",
                    quantity=2,
                    rate=0.004,
                    currency="USD",
                )
            ],
            False,
            None,
        ),
    ],
)
def test_apply_cost_breakdown_marks_incomplete_or_currency_mismatched_totals_unavailable(
    cost_breakdown,
    accounting_complete,
    expected_total,
):
    response = ChatResponse(
        usage=Usage(input_tokens=100, output_tokens=50, total_tokens=150)
    )
    response.apply_pricing(
        price_input_per_token=0.001,
        price_output_per_token=0.002,
        currency="USD",
    )

    response.apply_cost_breakdown(
        cost_breakdown,
        accounting_complete=accounting_complete,
    )

    if expected_total is None:
        assert response.cost_total is None
    else:
        assert response.cost_total == pytest.approx(expected_total)


@pytest.mark.unit
def test_apply_cost_breakdown_keeps_total_unset_without_chat_usage():
    response = ChatResponse()
    ocr = CostLineItem(
        operation="ocr",
        model="mistral-ocr-4-1",
        unit="page",
        quantity=1,
        rate=0.004,
        currency="USD",
    )

    response.apply_cost_breakdown([ocr])

    assert response.currency is None
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_breakdown == [ocr]
    assert response.cost_total is None


@pytest.mark.unit
def test_parsed_json_defaults_to_none():
    response = ChatResponse()
    assert response.parsed_json is None


@pytest.mark.unit
def test_parsed_json_can_be_set_on_construction():
    data = {"name": "test", "age": 30}
    response = ChatResponse(parsed_json=data)
    assert response.parsed_json == data


@pytest.mark.unit
def test_parsed_json_can_be_assigned_after_construction():
    response = ChatResponse()
    response.parsed_json = {"key": "value"}
    assert response.parsed_json == {"key": "value"}


@pytest.mark.unit
def test_parsed_model_defaults_to_none():
    response = ChatResponse()
    assert response.parsed_model is None


@pytest.mark.unit
def test_parsed_model_can_be_set_on_construction():
    response = ChatResponse(parsed_model={"any": "object"})
    assert response.parsed_model == {"any": "object"}


@pytest.mark.unit
def test_parsed_model_can_be_assigned_after_construction():
    response = ChatResponse()
    response.parsed_model = "some-value"
    assert response.parsed_model == "some-value"


@pytest.mark.unit
def test_parsed_json_and_parsed_model_coexist():
    data = {"name": "Alice", "age": 30}
    response = ChatResponse(parsed_json=data, parsed_model="model-instance")
    assert response.parsed_json == data
    assert response.parsed_model == "model-instance"


@pytest.mark.unit
def test_apply_pricing_without_usage_does_nothing():
    response = ChatResponse()
    response.apply_pricing(
        price_input_per_token=0.001,
        price_output_per_token=0.002,
        currency="EUR",
    )

    assert response.currency is None
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.unit
def test_chat_response_provider_data_defaults_to_none_for_backward_compatibility():
    response = ChatResponse(content="visible answer")

    assert response.provider_data is None


@pytest.mark.unit
def test_chat_response_accepts_provider_neutral_opaque_data():
    provider_data = {
        "example_provider": {
            "continuation": "opaque-value",
        },
    }

    response = ChatResponse(provider_data=provider_data)

    assert response.provider_data == provider_data


@pytest.mark.unit
def test_chat_response_provider_data_stays_out_of_visible_fields_and_repr():
    opaque_replay = "opaque-replay-sentinel"
    reasoning_events = [
        ReasoningEvent("Visible reasoning", "summary", 0, 0.0, 0.0),
    ]
    response = ChatResponse(
        content="Visible answer",
        reasoning_events=reasoning_events,
        provider_data={"deepseek": {"reasoning_replay": opaque_replay}},
    )

    assert response.provider_data == {
        "deepseek": {"reasoning_replay": opaque_replay},
    }
    assert response.content == "Visible answer"
    assert response.reasoning_events == reasoning_events

    rendered = repr(response)
    assert "provider_data" not in rendered
    assert opaque_replay not in rendered
    assert opaque_replay not in response.content
    assert all(opaque_replay not in event.text for event in response.reasoning_events)
