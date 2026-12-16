"""Credential-free facade and transport contracts for the Z.ai adapter."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
CORE_SOURCE = REPOSITORY_ROOT / "src"
PACKAGE_SOURCE = PACKAGE_ROOT / "src"
for source in (str(PACKAGE_SOURCE), str(CORE_SOURCE), str(REPOSITORY_ROOT)):
    if source not in sys.path:
        sys.path.insert(0, source)

import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.universal_adapter as universal_module
from llm_api_adapter.errors.config_errors import LLMReasoningLevelError
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    ToolChoiceError,
)
from llm_api_adapter.llm_registry.llm_registry import RegistrySpec
from llm_api_adapter.llms.transports import (
    JSONResponse,
    SSEEvent,
    SyncTransport,
    TransportRequest,
)
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.messages.chat_message import (
    AIMessage,
    ToolMessage,
    UserMessage,
)
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.models.tools.tool_call import ToolCall
from llm_api_adapter.models.tools.tool_spec import ToolSpec
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_zai.adapter import ZaiAdapter
from llm_api_adapter_zai.clients import ZaiAsyncClient
from llm_api_adapter_zai.plugin import PLUGIN


MODEL = "glm-5.3-flash"
GLM_54_MODEL = "glm-5.4"
FLASHX_MODEL = "glm-5.3-flashx"
FLASHX_LEGAL_MODEL = "glm-5.3-flashx-legal"
ZAI_MODEL_IDS = tuple(PLUGIN.model_metadata.organization_data["models"])
WEATHER_TOOL = ToolSpec(
    name="get_weather",
    description="Return the weather for a city.",
    json_schema={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)


class DummyResponseModel:
    """Response-model stand-in; Z.ai rejects portable response models locally."""


@dataclass
class FakeSyncTransport(SyncTransport):
    """Transport double that records requests and closes SSE iterators."""

    response: Any
    error: Exception | None = None
    stream_events: list[SSEEvent] = field(default_factory=list)
    requests: list[TransportRequest] = field(default_factory=list)
    sse_closed: bool = False

    def post_json(
        self,
        request: TransportRequest,
        *,
        http_error_handler=None,
    ) -> JSONResponse:
        self.requests.append(request)
        if self.error is not None:
            assert http_error_handler is not None
            http_error_handler(self.error)
        return JSONResponse(self.response)

    def post_multipart(
        self,
        request: TransportRequest,
        form,
        *,
        http_error_handler=None,
    ) -> JSONResponse:
        del request, form, http_error_handler
        raise AssertionError("Z.ai Chat Completions must not upload files")

    def post_sse(
        self,
        request: TransportRequest,
        *,
        http_error_handler=None,
        stream_error_handler=None,
    ) -> Iterator[SSEEvent]:
        del http_error_handler
        self.requests.append(request)

        def events() -> Iterator[SSEEvent]:
            try:
                for event in self.stream_events:
                    payload = event.data if isinstance(event.data, Mapping) else {}
                    if (
                        stream_error_handler is not None
                        and (
                            event.event == "error"
                            or payload.get("type") == "error"
                        )
                    ):
                        stream_error_handler(event)
                    yield event
            finally:
                self.sse_closed = True

        return events()


class FakeHTTPResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeHTTPError(Exception):
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = FakeHTTPResponse(status_code, payload)


def zai_response(
    *,
    prompt_tokens: int | None = 19,
    completion_tokens: int | None = 13,
    cached_tokens: int | None = None,
) -> dict[str, Any]:
    usage: dict[str, Any] = {}
    if prompt_tokens is not None:
        usage["prompt_tokens"] = prompt_tokens
    if completion_tokens is not None:
        usage["completion_tokens"] = completion_tokens
    if prompt_tokens is not None and completion_tokens is not None:
        usage["total_tokens"] = prompt_tokens + completion_tokens
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return {
        "id": "cmpl-zai-test",
        "object": "chat.completion",
        "created": 1_789_721_600,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Z.ai test."},
                "finish_reason": "stop",
            },
        ],
        "usage": usage,
    }


def zai_stream_events() -> list[SSEEvent]:
    metadata = {
        "id": "cmpl-zai-stream",
        "created": 1_789_721_600,
        "model": MODEL,
    }
    return [
        SSEEvent(
            event=None,
            data={
                **metadata,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    },
                ],
            },
        ),
        SSEEvent(
            event=None,
            data={
                **metadata,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_content": "First reason. ",
                            "content": "Hello ",
                        },
                        "finish_reason": None,
                    },
                ],
            },
        ),
        SSEEvent(
            event=None,
            data={
                **metadata,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "world"},
                        "finish_reason": "stop",
                    },
                ],
            },
        ),
        SSEEvent(
            event=None,
            data={
                **metadata,
                "choices": [],
                "usage": {
                    "prompt_tokens": 19,
                    "completion_tokens": 13,
                    "total_tokens": 32,
                    "prompt_tokens_details": {"cached_tokens": 5},
                },
            },
        ),
        SSEEvent(event=None, data="[DONE]", done=True),
    ]


@pytest.fixture
def zai_runtime(monkeypatch):
    from llm_api_adapter_zai.plugin import PLUGIN

    model_registry = RegistrySpec()
    assert PLUGIN.model_metadata is not None
    assert model_registry.register_organization_metadata(PLUGIN.model_metadata) is True

    service_provider_registry = ServiceProviderRegistry()
    PLUGIN.register(service_provider_registry)
    monkeypatch.setattr(universal_module, "LLM_REGISTRY", model_registry)
    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        service_provider_registry,
    )
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", model_registry)
    return model_registry


@pytest.mark.unit
@pytest.mark.parametrize(
    ("request_kwargs", "error_type", "message"),
    [
        (
            {"json_schema": {"type": "object", "properties": {}}},
            NotImplementedError,
            "structured output",
        ),
        (
            {"response_model": DummyResponseModel},
            NotImplementedError,
            "structured output",
        ),
    ],
)
def test_zai_rejects_structured_output_before_http(
    zai_runtime,
    request_kwargs,
    error_type,
    message,
):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    with pytest.raises(error_type, match=message):
        adapter.chat([UserMessage("Return JSON")], **request_kwargs)

    assert transport.requests == []


@pytest.mark.unit
@pytest.mark.parametrize("model", ZAI_MODEL_IDS)
def test_zai_rejects_non_auto_tool_choice_before_http(zai_runtime, model):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=model,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    with pytest.raises(ToolChoiceError, match="tool_choice|auto"):
        adapter.chat(
            [UserMessage("Use the weather tool")],
            tools=[WEATHER_TOOL],
            tool_choice="none",
        )

    assert transport.requests == []


@pytest.mark.unit
def test_core_e2e_selects_auto_tool_choice_from_zai_registry(
    zai_runtime,
    monkeypatch,
):
    from tests.e2e import harness as e2e_harness

    monkeypatch.setattr(e2e_harness, "LLM_REGISTRY", zai_runtime)

    assert (
        e2e_harness.select_tool_choice_for_model(
            "zai",
            MODEL,
            WEATHER_TOOL.name,
        )
        == "auto"
    )


@pytest.mark.unit
@pytest.mark.parametrize("model", ZAI_MODEL_IDS)
def test_zai_maps_canonical_reasoning_level_before_http(zai_runtime, model):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=model,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    adapter.chat(
        [UserMessage("Explain the answer")],
        reasoning_level="medium",
    )

    assert transport.requests[0].payload["thinking"] == {"type": "enabled"}
    assert transport.requests[0].payload["reasoning_effort"] == "high"


@pytest.mark.unit
def test_zai_rejects_unknown_reasoning_level_before_http(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    with pytest.raises(LLMReasoningLevelError, match="Unknown reasoning level"):
        adapter.chat(
            [UserMessage("Explain the answer")],
            reasoning_level="unsupported",
        )

    assert transport.requests == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "input_rate", "output_rate", "cached_input_rate"),
    [
        (GLM_54_MODEL, 1.4, 4.4, 0.26),
        (MODEL, 0.15, 0.5, 0.03),
        (FLASHX_MODEL, 0.37, 1.25, 0.075),
        (FLASHX_LEGAL_MODEL, 0.37, 1.25, 0.075),
    ],
)
def test_zai_registers_model_profile_and_prices(
    zai_runtime,
    model,
    input_rate,
    output_rate,
    cached_input_rate,
):
    model_spec = zai_runtime.organizations["zai"].models[model]
    assert model_spec.limits.context_window_tokens == 1_000_000
    assert model_spec.limits.max_output_tokens == 131_072
    assert model_spec.reasoning_capability.allowed_values == ("low", "high", "max")
    assert [rule.handler for rule in model_spec.request_rules.rules] == [
        "restrict_tool_choice",
    ]
    assert model_spec.request_rules.rules[0].arguments == {
        "allowed_values": ["auto"],
    }
    assert {
        (exception.capability_id, exception.behavior_id)
        for exception in model_spec.capability_exceptions
    } == {
        ("tool_choice_none", "rejected_before_transport"),
        ("tool_choice_any", "rejected_before_transport"),
        ("tool_choice_named", "rejected_before_transport"),
        ("structured_output_schema", "rejected_before_transport"),
        ("structured_output_model", "rejected_before_transport"),
        ("pdf_url", "rejected_before_transport"),
        ("pdf_bytes", "rejected_before_transport"),
        ("reasoning_control", "none_falls_back_to_minimum"),
        ("provider_continuation", "ignored"),
    }
    tier = model_spec.pricing_tiers.tiers[0]
    assert tier.in_per_token == pytest.approx(input_rate / 1_000_000)
    assert tier.out_per_token == pytest.approx(output_rate / 1_000_000)
    assert tier.cache_read_in_per_token == pytest.approx(
        cached_input_rate / 1_000_000,
    )

    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=model,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(
        {
            **zai_response(
                prompt_tokens=100,
                completion_tokens=40,
                cached_tokens=25,
            ),
            "model": model,
        },
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat([UserMessage("Price this Z.ai model request")])

    assert transport.requests[0].payload["model"] == model
    assert response.model == model
    assert response.cost_input == pytest.approx(
        (25 * cached_input_rate + 75 * input_rate) / 1_000_000,
    )
    assert response.cost_output == pytest.approx(40 * output_rate / 1_000_000)


@pytest.mark.unit
def test_zai_rejects_unlisted_model_capability_before_http(zai_runtime):
    model = "glm-5.3-flash-latest"
    with pytest.warns(UserWarning, match="not verified"):
        adapter = UniversalLLMAPIAdapter(
            organization="zai",
            model=model,
            api_key="zai-test-key",
        )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    with pytest.raises(
        (LLMAPIError, NotImplementedError),
        match="not verified|capability|supported",
    ):
        adapter.chat(
            [UserMessage("Use the weather tool")],
            tools=[WEATHER_TOOL],
        )

    assert transport.requests == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "document",
    [
        DocumentPart(url="https://example.test/brief.pdf"),
        DocumentPart(data=b"%PDF-1.7", media_type="application/pdf"),
    ],
    ids=["url", "bytes"],
)
def test_zai_rejects_document_parts_before_http(zai_runtime, document):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    with pytest.raises(ValueError, match="DocumentPart|document"):
        adapter.chat(
            [UserMessage("Summarize this document", files=[document])],
        )

    assert transport.requests == []


@pytest.mark.unit
@pytest.mark.parametrize("parallel_tool_calls", [False, True])
def test_zai_rejects_unverified_tool_combination_before_http(
    zai_runtime,
    parallel_tool_calls,
):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    with pytest.raises(NotImplementedError, match="parallel_tool_calls"):
        adapter.chat(
            [UserMessage("Use the weather tool")],
            tools=[WEATHER_TOOL],
            parallel_tool_calls=parallel_tool_calls,
        )

    assert transport.requests == []


@pytest.mark.unit
def test_zai_maps_auto_tools_at_the_128_declaration_limit(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport
    tools = [
        ToolSpec(name=f"tool_{index}", json_schema={"type": "object"})
        for index in range(128)
    ]

    adapter.chat(
        [UserMessage("Choose a tool")],
        tools=tools,
        tool_choice="auto",
    )

    request = transport.requests[0]
    assert request.payload["tool_choice"] == "auto"
    assert len(request.payload["tools"]) == 128
    assert request.payload["tools"][0] == {
        "type": "function",
        "function": {
            "name": "tool_0",
            "parameters": {"type": "object"},
        },
    }


@pytest.mark.unit
def test_zai_rejects_more_than_128_tools_before_http(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport
    tools = [
        ToolSpec(name=f"tool_{index}", json_schema={"type": "object"})
        for index in range(129)
    ]

    with pytest.raises(ValueError, match="at most 128"):
        adapter.chat([UserMessage("Choose a tool")], tools=tools)

    assert transport.requests == []


@pytest.mark.unit
def test_zai_preserves_tool_result_history_in_openai_payload(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    adapter.chat(
        [
            UserMessage("What is the weather in Paris?"),
            AIMessage(
                content="",
                tool_calls=[
                    ToolCall(
                        name="get_weather",
                        arguments={"city": "Paris"},
                        call_id="call-1",
                    ),
                ],
            ),
            ToolMessage(
                content='{"temperature_c": 18}',
                tool_call_id="call-1",
            ),
            UserMessage("Now summarize it."),
        ],
        tools=[WEATHER_TOOL],
        tool_choice="auto",
    )

    assert transport.requests[0].payload["messages"] == [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": '{"temperature_c": 18}',
        },
        {"role": "user", "content": "Now summarize it."},
    ]


@pytest.mark.unit
@pytest.mark.parametrize("model", ZAI_MODEL_IDS)
def test_zai_facade_dict_tool_history_uses_caller_history_with_previous_response(
    zai_runtime, model
):
    """Dictionary tool turns retain associations and previous_response adds no replay field."""
    adapter = UniversalLLMAPIAdapter(
        organization="zai", model=model, api_key="zai-test-key"
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport
    messages = [
        {"role": "user", "content": "Get the forecast."},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call-forecast-4",
            "type": "function",
            "function": {
                "name": "get_weather", "arguments": '{"city":"Rome"}'
            },
        }]},
        {"role": "tool", "tool_call_id": "call-forecast-4", "content": "sunny"},
        {"role": "user", "content": "Summarize the forecast."},
    ]

    previous_response = ChatResponse(
        model=model,
        response_id="caller-response-id",
        provider_data={"opaque": "provider-replay-sentinel"},
    )
    adapter.chat(
        messages,
        tools=[WEATHER_TOOL],
        tool_choice="auto",
        previous_response=previous_response,
    )

    assert len(transport.requests) == 1
    payload = transport.requests[0].payload
    assert payload["messages"] == [
        {"role": "user", "content": "Get the forecast."},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call-forecast-4", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"city": "Rome"}'
            }
        }]},
        {"role": "tool", "tool_call_id": "call-forecast-4", "content": "sunny"},
        {"role": "user", "content": "Summarize the forecast."},
    ]
    assert payload["tool_choice"] == "auto"
    assert payload["tools"] == [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    assert set(payload) == {"model", "messages", "tools", "tool_choice"}
    adapter.chat(messages, tools=[WEATHER_TOOL], tool_choice="auto")
    assert len(transport.requests) == 2
    assert transport.requests[1].payload == payload
    assert "previous_response" not in payload and "previous_response_id" not in payload


@pytest.mark.unit
@pytest.mark.parametrize(
    ("image", "expected_url"),
    [
        (
            ImagePart(url="https://example.test/cat.png"),
            "https://example.test/cat.png",
        ),
        (
            ImagePart(url="data:image/png;base64,aW1hZ2U="),
            "data:image/png;base64,aW1hZ2U=",
        ),
        (
            ImagePart(data=b"image", media_type="image/png"),
            "data:image/png;base64,aW1hZ2U=",
        ),
    ],
    ids=["url", "data-url", "bytes-as-data-url"],
)
@pytest.mark.parametrize("model", ZAI_MODEL_IDS)
def test_zai_serializes_image_url_and_data_url_parts(
    zai_runtime,
    image,
    expected_url,
    model,
):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=model,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    adapter.chat(
        [UserMessage("Describe this image", files=[image])],
    )

    assert transport.requests[0].payload["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image"},
                {
                    "type": "image_url",
                    "image_url": {"url": expected_url},
                },
            ],
        },
    ]


@pytest.mark.integration
def test_zai_facade_chat_uses_official_endpoint_and_normalizes_response(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(zai_response())
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [UserMessage("Hello")],
        max_tokens=64,
        timeout_s=12.5,
    )

    assert response.content == "Z.ai test."
    assert response.response_id == "cmpl-zai-test"
    assert response.model == MODEL
    assert response.usage is not None
    assert response.usage.total_tokens == 32

    request = transport.requests[0]
    assert request.url == "https://api.z.ai/api/paas/v4/chat/completions"
    assert request.headers_dict() == {
        "Authorization": "Bearer zai-test-key",
        "Content-Type": "application/json",
    }
    assert request.timeout == 12.5
    assert request.payload["model"] == MODEL
    assert request.payload["messages"] == [{"role": "user", "content": "Hello"}]
    assert request.payload["max_tokens"] == 64
    assert "stream" not in request.payload


@pytest.mark.integration
def test_zai_sync_stream_reconstructs_deltas_and_usage(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport({}, stream_events=zai_stream_events())
    adapter.adapter._sync_transport = transport
    completed = []
    reasoning = []

    output = list(
        adapter.stream_chat(
            [UserMessage("Hello")],
            max_tokens=64,
            capture_reasoning=True,
            on_done=completed.append,
            on_reasoning=reasoning.append,
        )
    )

    assert output == ["Hello ", "world"]
    assert completed[0].content == "Hello world"
    assert completed[0].usage is not None
    assert completed[0].usage.total_tokens == 32
    assert completed[0].usage.cached_tokens == 5
    assert completed[0].cost_input == pytest.approx(
        (5 * 0.03 + 14 * 0.15) / 1_000_000,
    )
    assert completed[0].cost_output == pytest.approx(13 * 0.50 / 1_000_000)
    assert completed[0].cost_total == pytest.approx(
        completed[0].cost_input + completed[0].cost_output,
    )
    assert [event.text for event in completed[0].reasoning_events] == [
        "First reason. ",
    ]
    assert [event.text for event in reasoning] == ["First reason. "]
    assert all("First reason." not in text for text in output)
    assert transport.requests[0].url == (
        "https://api.z.ai/api/paas/v4/chat/completions"
    )
    assert transport.requests[0].payload["stream"] is True
    assert transport.sse_closed is True


def test_zai_httpx_async_chat_matches_sync_request_contract(zai_runtime, monkeypatch):
    from llm_api_adapter_zai.clients import async_client as async_client_module

    requests = []

    async def fake_async_request(url, **kwargs):
        requests.append((url, kwargs))
        return zai_response()

    monkeypatch.setattr(async_client_module, "async_request", fake_async_request)
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )

    response = asyncio.run(
        adapter.achat(
            [UserMessage("Hello")],
            max_tokens=64,
            timeout_s=12.5,
        )
    )

    assert response.content == "Z.ai test."
    assert response.usage is not None
    assert response.usage.total_tokens == 32
    assert requests[0][0] == "https://api.z.ai/api/paas/v4/chat/completions"
    assert requests[0][1]["headers"] == {
        "Authorization": "Bearer zai-test-key",
        "Content-Type": "application/json",
    }
    assert requests[0][1]["payload"] == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 64,
    }
    assert requests[0][1]["timeout"] == 12.5


def test_zai_httpx_async_stream_matches_sync_sse_lifecycle(
    zai_runtime,
    monkeypatch,
):
    requests = []
    stream_closed = False

    def fake_async_stream_request(url, **kwargs):
        requests.append((url, kwargs))

        async def events():
            nonlocal stream_closed
            try:
                for event in zai_stream_events():
                    yield event
            finally:
                stream_closed = True

        return events()

    monkeypatch.setattr(
        ZaiAsyncClient,
        "_get_async_stream_request",
        staticmethod(fake_async_stream_request),
    )
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    completed = []

    async def collect() -> list[str]:
        output = []
        async for text in adapter.astream_chat(
            [UserMessage("Hello")],
            max_tokens=64,
            capture_reasoning=True,
            on_done=completed.append,
        ):
            output.append(text)
        return output

    output = asyncio.run(collect())

    assert output == ["Hello ", "world"]
    assert completed[0].content == "Hello world"
    assert completed[0].usage is not None
    assert completed[0].usage.total_tokens == 32
    assert stream_closed is True
    assert requests[0][0] == "https://api.z.ai/api/paas/v4/chat/completions"
    assert requests[0][1]["payload"]["stream"] is True


@pytest.mark.parametrize(
    ("status_code", "error_type", "expected_error"),
    [
        (401, "authentication_error", LLMAPIAuthorizationError),
        (429, "rate_limit_error", LLMAPIRateLimitError),
        (500, "api_error", LLMAPIServerError),
    ],
)
def test_zai_normalizes_chat_completions_http_failures(
    zai_runtime,
    status_code,
    error_type,
    expected_error,
):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        {},
        error=FakeHTTPError(
            status_code,
            {"error": {"type": error_type, "message": "Z.ai failure"}},
        ),
    )

    with pytest.raises(expected_error, match="Z.ai failure"):
        adapter.chat([UserMessage("Hello")])


def test_zai_stream_error_is_mapped_and_closes_resources(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    transport = FakeSyncTransport(
        {},
        stream_events=[
            SSEEvent(
                event="error",
                data={
                    "error": {
                        "type": "rate_limit_error",
                        "message": "Z.ai stream rate limit",
                    },
                },
            ),
        ],
    )
    adapter.adapter._sync_transport = transport

    with pytest.raises(LLMAPIRateLimitError, match="Z.ai stream rate limit"):
        list(adapter.stream_chat([UserMessage("Hello")]))

    assert transport.sse_closed is True


@pytest.mark.integration
def test_zai_reports_usage_and_verified_usd_costs(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        zai_response(prompt_tokens=100, completion_tokens=40, cached_tokens=25),
    )

    response = adapter.chat([UserMessage("Price this request")])

    assert response.usage is not None
    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 40
    assert response.usage.total_tokens == 140
    assert response.usage.cached_tokens == 25
    assert response.currency == "USD"
    assert response.cost_input == pytest.approx(
        (25 * 0.03 + 75 * 0.15) / 1_000_000,
    )
    assert response.cost_output == pytest.approx(40 * 0.50 / 1_000_000)
    assert response.cost_total == pytest.approx(
        response.cost_input + response.cost_output,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cached_tokens", "expected_input_rate"),
    [
        (100, 0.03),
        (0, 0.15),
    ],
    ids=["all-cache-hit", "all-cache-miss"],
)
def test_zai_prices_cache_hit_and_cache_miss_rates(
    zai_runtime,
    cached_tokens,
    expected_input_rate,
):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        zai_response(
            prompt_tokens=100,
            completion_tokens=40,
            cached_tokens=cached_tokens,
        ),
    )

    response = adapter.chat([UserMessage("Price this request")])

    assert response.usage is not None
    assert response.usage.cached_tokens == cached_tokens
    assert response.cost_input == pytest.approx(
        100 * expected_input_rate / 1_000_000,
    )
    assert response.cost_output == pytest.approx(40 * 0.50 / 1_000_000)
    assert response.cost_total == pytest.approx(
        response.cost_input + response.cost_output,
    )


@pytest.mark.unit
def test_zai_keeps_input_and_total_cost_unknown_when_cache_split_is_missing(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        zai_response(prompt_tokens=100, completion_tokens=40),
    )

    response = adapter.chat([UserMessage("Price without cache details")])

    assert response.usage is not None
    assert response.usage.cached_tokens is None
    assert response.cost_input is None
    assert response.cost_output == pytest.approx(40 * 0.50 / 1_000_000)
    assert response.cost_total is None

@pytest.mark.unit
def test_zai_preserves_reported_zero_usage_and_zero_costs(zai_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        zai_response(prompt_tokens=0, completion_tokens=0, cached_tokens=0),
    )

    response = adapter.chat([UserMessage("Report zero usage")])

    assert response.usage is not None
    assert response.usage.input_tokens == 0
    assert response.usage.output_tokens == 0
    assert response.usage.total_tokens == 0
    assert response.usage.cached_tokens == 0
    assert response.cost_input == 0
    assert response.cost_output == 0
    assert response.cost_total == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "expected_input",
        "expected_output",
        "expected_cached",
    ),
    [
        (None, 40, None, None, 40, None),
        (100, None, 0, 100, None, 0),
    ],
    ids=["input-omitted", "output-omitted"],
)
def test_zai_preserves_partial_usage_and_prices_only_known_components(
    zai_runtime,
    prompt_tokens,
    completion_tokens,
    cached_tokens,
    expected_input,
    expected_output,
    expected_cached,
):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        zai_response(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        ),
    )

    response = adapter.chat([UserMessage("Preserve partial usage")])

    assert response.usage is not None
    assert response.usage.input_tokens == expected_input
    assert response.usage.output_tokens == expected_output
    assert response.usage.total_tokens is None
    assert response.usage.cached_tokens == expected_cached
    if expected_input is None:
        assert response.cost_input is None
        assert response.cost_output is None
    else:
        assert response.cost_input == pytest.approx(100 * 0.15 / 1_000_000)
        assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.unit
def test_zai_leaves_cost_unset_when_usage_is_missing(zai_runtime):
    payload = zai_response()
    payload.pop("usage")
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(payload)

    response = adapter.chat([UserMessage("No usage please")])

    assert response.usage is None
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "usage",
    [
        {},
        {
            "prompt_tokens": "100",
            "completion_tokens": 40,
            "total_tokens": 140,
        },
        {"prompt_tokens": -1, "completion_tokens": 40, "total_tokens": 39},
        {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 999},
    ],
)
def test_zai_leaves_cost_unset_for_malformed_usage(zai_runtime, usage):
    payload = zai_response()
    payload["usage"] = usage
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(payload)

    response = adapter.chat([UserMessage("Validate usage")])

    assert response.usage is None
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.unit
@pytest.mark.parametrize("cached_tokens", [True, "25", -1, 101])
def test_zai_does_not_apply_cache_discount_for_invalid_cache_tokens(
    zai_runtime,
    cached_tokens,
):
    payload = zai_response(prompt_tokens=100, completion_tokens=40)
    payload["usage"]["prompt_tokens_details"] = {
        "cached_tokens": cached_tokens,
    }
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model=MODEL,
        api_key="zai-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(payload)

    response = adapter.chat([UserMessage("Ignore malformed cache details")])

    assert response.usage is not None
    assert response.usage.cached_tokens is None
    assert response.cost_input is None
    assert response.cost_output == pytest.approx(40 * 0.50 / 1_000_000)
    assert response.cost_total is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_usage", "expected"),
    [
        ({"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}, (4, 3, 7, None)),
        ({"prompt_tokens": 4, "completion_tokens": 3}, (4, 3, 7, None)),
        ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, (0, 0, 0, None)),
        ({"prompt_tokens": 4}, (4, None, None, None)),
        ({"completion_tokens": 3}, (None, 3, None, None)),
        ({"total_tokens": 7}, (None, None, 7, None)),
        ({"prompt_tokens": 4, "completion_tokens": None}, (4, None, None, None)),
        ({"prompt_tokens": None, "completion_tokens": 3}, (None, 3, None, None)),
        ({"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}, None),
        ({}, None),
        (None, None),
        ([], None),
        ({"prompt_tokens": True, "completion_tokens": 3, "total_tokens": 4}, None),
        ({"prompt_tokens": 4, "completion_tokens": False, "total_tokens": 4}, None),
        ({"prompt_tokens": 4, "total_tokens": True}, None),
        ({"prompt_tokens": -1, "completion_tokens": 3, "total_tokens": 2}, None),
        ({"prompt_tokens": 4, "completion_tokens": -1, "total_tokens": 3}, None),
        ({"prompt_tokens": 4, "total_tokens": -1}, None),
        ({"prompt_tokens": 4.0, "completion_tokens": 3, "total_tokens": 7}, None),
        ({"prompt_tokens": 4, "completion_tokens": "3", "total_tokens": 7}, None),
        ({"prompt_tokens": 4, "total_tokens": "7"}, None),
        ({"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 8}, None),
        ({"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": None}, (8, 3, 11, None)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 0}}, (8, 3, 11, 0)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}, (8, 3, 11, 4)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 8}}, (8, 3, 11, 8)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": True}}, (8, 3, 11, None)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": "4"}}, (8, 3, 11, None)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": -1}}, (8, 3, 11, None)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 9}}, (8, 3, 11, None)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "prompt_tokens_details": []}, (8, 3, 11, None)),
        ({"prompt_tokens": 8, "completion_tokens": 3, "cached_tokens": 4}, (8, 3, 11, None)),
        ({"completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}}, (None, 3, None, None)),
    ],
    ids=[
        "complete", "sum-from-components", "reported-zero", "input-only", "output-only", "total-only",
        "null-output", "null-input", "all-null", "empty", "null-object", "non-object",
        "boolean-input", "boolean-output", "boolean-total", "negative-input", "negative-output",
        "negative-total", "float-input", "string-output", "string-total", "contradictory-total",
        "null-total-uses-sum", "cache-zero", "cache-partial", "cache-full", "cache-boolean",
        "cache-string", "cache-negative", "cache-above-input", "non-object-cache-details",
        "top-level-cache-is-ignored", "cache-without-input",
    ],
)
def test_zai_native_usage_parser_preserves_reported_counts_and_cache_subset(raw_usage, expected):
    """Keep native usage parsing exact for present, absent, invalid, and cache counts."""
    from llm_api_adapter_zai.adapter import ZaiUsage

    parsed = ZaiAdapter._parse_usage(raw_usage)
    if expected is None:
        assert parsed is None
        return

    assert isinstance(parsed, ZaiUsage)
    assert (
        parsed.input_tokens,
        parsed.output_tokens,
        parsed.total_tokens,
        parsed.cached_tokens,
    ) == expected
    assert parsed.cache_write_tokens is None
