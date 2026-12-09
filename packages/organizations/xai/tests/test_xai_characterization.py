"""Gap-focused characterization of the native xAI implementation."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import inspect
from pathlib import Path
import sys
from typing import Any

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.universal_adapter as universal_module
import llm_api_adapter_xai.clients.async_client as async_client_module
from llm_api_adapter.errors.llm_api_error import (
    InvalidToolSchemaError,
    JSONSchemaError,
)
from llm_api_adapter.errors.config_errors import LLMReasoningLevelError
from llm_api_adapter.llm_registry.llm_registry import RegistrySpec
from llm_api_adapter.llms.transports import (
    JSONResponse,
    SSEEvent,
    SyncTransport,
    TransportRequest,
)
from llm_api_adapter.models.messages.chat_message import (
    AIMessage,
    Messages,
    Prompt,
    ToolMessage,
    UserMessage,
)
from llm_api_adapter.models.messages.file_parts import DocumentPart
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.tools import ToolCall, ToolSpec
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

from llm_api_adapter_xai.adapter import XAIAdapter
from llm_api_adapter_xai.clients.async_client import XAIResponsesAsyncClient
from llm_api_adapter_xai.clients.sync_client import XAIResponsesSyncClient
import llm_api_adapter_xai.clients.sync_client as sync_client_module
from llm_api_adapter_xai.plugin import PLUGIN


MODELS = ("grok-4.7", "grok-4.6", "grok-4.5")


def _response(model: str, *, status: str = "completed") -> dict[str, Any]:
    return {
        "object": "response",
        "id": f"response-{model}",
        "model": model,
        "status": status,
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "native answer"}],
            },
        ],
        "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
    }


def _event(kind: str, data: Mapping[str, Any]) -> SSEEvent:
    return SSEEvent(event=kind, data=dict(data))


@dataclass
class RecordingTransport(SyncTransport):
    payload: Any
    events: list[SSEEvent] = field(default_factory=list)
    requests: list[TransportRequest] = field(default_factory=list)
    multipart_requests: list[TransportRequest] = field(default_factory=list)

    def post_json(self, request: TransportRequest, *, http_error_handler=None):
        self.requests.append(request)
        return JSONResponse(self.payload)

    def post_multipart(self, request, form, *, http_error_handler=None):
        self.multipart_requests.append(request)
        return JSONResponse({"id": "uploaded-file"})

    def post_sse(
        self,
        request: TransportRequest,
        *,
        http_error_handler=None,
        stream_error_handler=None,
    ) -> Iterator[SSEEvent]:
        self.requests.append(request)
        return iter(self.events)


@pytest.fixture
def xai_runtime(monkeypatch):
    registry = RegistrySpec()
    assert PLUGIN.model_metadata is not None
    registry.register_organization_metadata(PLUGIN.model_metadata)
    providers = ServiceProviderRegistry()
    PLUGIN.register(providers)
    monkeypatch.setattr(universal_module, "LLM_REGISTRY", registry)
    monkeypatch.setattr(universal_module, "SERVICE_PROVIDER_REGISTRY", providers)
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", registry)
    return registry


@pytest.mark.unit
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("method", ("chat", "achat", "stream_chat", "astream_chat"))
def test_registered_models_exercise_each_native_method(
    xai_runtime,
    monkeypatch,
    model: str,
    method: str,
):
    """Every registered profile reaches its actual native request entry point."""
    adapter = UniversalLLMAPIAdapter(
        organization="xai", api_key="offline-test-key", model=model,
    ).adapter
    sync_transport = RecordingTransport(
        _response(model),
        events=[
            _event(
                "response.created",
                {"type": "response.created", "response": {"id": "s", "model": model}},
            ),
            _event(
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "native "},
            ),
            _event(
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "answer"},
            ),
        ],
    )
    adapter._client._sync_transport = sync_transport
    async_calls: list[tuple[str, dict[str, Any]]] = []

    async def request(url: str, *, headers, payload, timeout, http_error_handler):
        async_calls.append((url, payload))
        return _response(model)

    def stream_request(
        url: str,
        *,
        headers,
        payload,
        timeout,
        http_error_handler,
        stream_error_handler,
    ):
        async_calls.append((url, payload))

        async def events():
            for event in sync_transport.events:
                yield event

        return events()

    monkeypatch.setattr(async_client_module, "async_request", request)
    monkeypatch.setattr(async_client_module, "async_stream_request", stream_request)

    if method == "chat":
        result = adapter.chat(messages=[UserMessage("say hi")])
        assert isinstance(result, ChatResponse)
        assert result.content == "native answer"
        request_url, request_payload = (
            sync_transport.requests[0].url,
            sync_transport.requests[0].payload,
        )
    elif method == "achat":
        result = asyncio.run(adapter.achat(messages=[UserMessage("say hi")]))
        assert isinstance(result, ChatResponse)
        assert result.content == "native answer"
        request_url, request_payload = async_calls[0]
    elif method == "stream_chat":
        completed: list[ChatResponse] = []
        chunks = list(adapter.stream_chat(
            messages=[UserMessage("say hi")], on_done=completed.append,
        ))
        assert "".join(chunks) == "native answer"
        assert completed[0].content == "native answer"
        request_url, request_payload = (
            sync_transport.requests[0].url,
            sync_transport.requests[0].payload,
        )
    else:
        async def consume():
            completed: list[ChatResponse] = []
            chunks = [text async for text in adapter.astream_chat(
                messages=[UserMessage("say hi")], on_done=completed.append,
            )]
            return chunks, completed

        chunks, completed = asyncio.run(consume())
        assert "".join(chunks) == "native answer"
        assert completed[0].content == "native answer"
        request_url, request_payload = async_calls[0]

    assert request_url == "https://api.x.ai/v1/responses"
    assert request_payload["model"] == model
    if method in {"stream_chat", "astream_chat"}:
        assert request_payload["stream"] is True


@pytest.mark.unit
def test_native_constructor_and_callable_kinds_are_stable():
    adapter_signature = inspect.signature(XAIAdapter)
    assert tuple(adapter_signature.parameters)[:2] == ("api_key", "model")
    assert adapter_signature.parameters["company"].default == "xai"
    assert adapter_signature.parameters["transport"].default == "requests"
    assert adapter_signature.parameters["endpoint"].default == "https://api.x.ai/v1/responses"
    assert tuple(inspect.signature(XAIResponsesSyncClient).parameters) == (
        "api_key", "transport", "endpoint",
    )
    assert tuple(inspect.signature(XAIResponsesAsyncClient).parameters) == (
        "api_key", "endpoint",
    )
    sync_client = XAIResponsesSyncClient("offline-test-key")
    async_client = XAIResponsesAsyncClient("offline-test-key")
    assert sync_client.transport == "requests"
    assert sync_client.endpoint == "https://api.x.ai/v1/responses"
    assert async_client.endpoint == "https://api.x.ai/v1/responses"
    for method in (
        XAIResponsesSyncClient.create,
        XAIResponsesSyncClient.stream,
        XAIResponsesAsyncClient.create,
        XAIResponsesAsyncClient.stream,
    ):
        parameters = inspect.signature(method).parameters
        assert parameters["model"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["model"].default is inspect.Parameter.empty
        assert parameters["timeout"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["timeout"].default is None
        assert next(reversed(parameters.values())).kind is inspect.Parameter.VAR_KEYWORD
    assert inspect.iscoroutinefunction(XAIAdapter.achat)
    assert inspect.isgeneratorfunction(XAIAdapter.stream_chat)
    assert inspect.isasyncgenfunction(XAIAdapter.astream_chat)
    assert not inspect.iscoroutinefunction(XAIResponsesSyncClient.create)
    assert not inspect.isgeneratorfunction(XAIResponsesSyncClient.stream)
    assert inspect.iscoroutinefunction(XAIResponsesAsyncClient.create)
    # Native async stream is an ordinary factory returning an async iterator.
    assert not inspect.iscoroutinefunction(XAIResponsesAsyncClient.stream)
    assert not inspect.isasyncgenfunction(XAIResponsesAsyncClient.stream)
    assert inspect.iscoroutinefunction(XAIResponsesAsyncClient.upload_file)


@pytest.mark.unit
@pytest.mark.parametrize(
    "history",
    [
        [Prompt("system"), UserMessage("question")],
        [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
        ],
        [
            Prompt("system"),
            {"role": "user", "content": "question"},
            AIMessage(content="", tool_calls=[]),
            ToolMessage(content="result", tool_call_id="call-1"),
        ],
    ],
    ids=("typed", "dictionary", "mixed-tool-history"),
)
def test_native_history_shapes_remain_full_and_ordered(xai_runtime, history):
    adapter = XAIAdapter(api_key="offline-test-key", model="grok-4.6")
    transport = RecordingTransport(_response("grok-4.6"))
    adapter._client._sync_transport = transport

    adapter.chat(messages=history, previous_response=object())

    payload = transport.requests[0].payload
    assert payload.get("instructions") == "system"
    assert payload["input"][0] == {"role": "user", "content": "question"}
    assert "previous_response_id" not in payload
    assert "store" not in payload
    assert "include" not in payload
    if len(history) == 4:
        # An empty assistant turn with no calls normalizes away; the following
        # tool result remains as a Responses function-call output.
        assert payload["input"][1:] == [
            {"type": "function_call_output", "call_id": "call-1", "output": "result"},
        ]


@pytest.mark.unit
def test_assistant_history_keeps_per_call_serialization_error_precedence():
    history = Messages(
        [
            AIMessage(
                content="",
                tool_calls=[
                    ToolCall(
                        name="first",
                        arguments={"invalid": object()},
                        call_id="valid-id",
                    ),
                    ToolCall(name="second", arguments={}, call_id=None),
                ],
            )
        ]
    )

    with pytest.raises(TypeError, match="not JSON serializable"):
        XAIAdapter._to_xai_responses_input(history)


@pytest.mark.unit
def test_raw_native_clients_keep_full_endpoints_and_stream_flags(monkeypatch):
    sync_client = XAIResponsesSyncClient(
        "offline-test-key", endpoint="https://gateway.example/prefix/v1/responses",
    )
    sync_transport = RecordingTransport(_response("grok-4.6"))
    sync_client._sync_transport = sync_transport
    sync_client.create(model="grok-4.6", extra_raw={"preserved": True})
    sync_stream = sync_client.stream(
        model="grok-4.6", stream=False, stream_options={"raw": True},
    )
    assert len(sync_transport.requests) == 1
    with pytest.raises(StopIteration):
        next(sync_stream)

    assert sync_transport.requests[0].url == "https://gateway.example/prefix/v1/responses"
    assert sync_transport.requests[0].payload == {
        "model": "grok-4.6", "extra_raw": {"preserved": True},
    }
    assert sync_transport.requests[1].payload == {
        "model": "grok-4.6", "stream": True,
        "stream_options": {"include_usage": True},
    }

    async_calls: list[tuple[str, dict[str, Any]]] = []

    async def request(url, *, headers, payload, timeout, http_error_handler):
        async_calls.append((url, payload))
        return _response("grok-4.6")

    def stream_request(
        url,
        *,
        headers,
        payload,
        timeout,
        http_error_handler,
        stream_error_handler,
    ):
        async_calls.append((url, payload))

        async def events():
            if False:
                yield SSEEvent()

        return events()

    monkeypatch.setattr(async_client_module, "async_request", request)
    monkeypatch.setattr(async_client_module, "async_stream_request", stream_request)
    async_client = XAIResponsesAsyncClient(
        "offline-test-key", endpoint="https://gateway.example/prefix/v1/responses",
    )

    async def use_raw_client():
        await async_client.create(model="grok-4.6", extra_raw={"preserved": True})
        source = async_client.stream(model="grok-4.6", stream=False)
        assert len(async_calls) == 1
        await anext(source, None)

    asyncio.run(use_raw_client())
    assert async_calls[0] == (
        "https://gateway.example/prefix/v1/responses",
        {"model": "grok-4.6", "extra_raw": {"preserved": True}},
    )
    assert async_calls[1][0] == "https://gateway.example/prefix/v1/responses"
    assert async_calls[1][1] == {
        "model": "grok-4.6", "stream": True,
        "stream_options": {"include_usage": True},
    }


@pytest.mark.unit
def test_async_stream_factory_and_http_open_wait_for_first_source_consumption(monkeypatch):
    observations: list[str] = []

    async def request(url, *, headers, payload, timeout, http_error_handler):
        raise AssertionError("unexpected JSON request")

    def stream_request(
        url,
        *,
        headers,
        payload,
        timeout,
        http_error_handler,
        stream_error_handler,
    ):
        observations.append("source-bound")

        async def events():
            observations.append("http-opened")
            yield _event("response.output_text.delta", {"delta": "x"})

        return events()

    monkeypatch.setattr(async_client_module, "async_request", request)
    monkeypatch.setattr(async_client_module, "async_stream_request", stream_request)
    client = XAIResponsesAsyncClient("offline-test-key")
    source = client.stream(model="grok-4.6")
    assert observations == []

    async def consume_once():
        return await anext(source)

    first = asyncio.run(consume_once())
    assert observations == ["source-bound", "http-opened"]
    assert first.data == {"delta": "x"}


@pytest.mark.unit
def test_native_sync_stream_factory_and_http_open_wait_for_first_consumption(monkeypatch):
    import requests_mock

    from llm_api_adapter.llms.transports import create_sync_transport

    observations: list[str] = []
    real_factory = create_sync_transport

    def recording_factory(name: object):
        observations.append(f"factory:{name}")
        transport = real_factory(name)
        real_post_sse = transport.post_sse

        def recording_post_sse(request, **kwargs):
            observations.append(f"source:{request.url}")
            return real_post_sse(request, **kwargs)

        transport.post_sse = recording_post_sse
        return transport

    monkeypatch.setattr(sync_client_module, "create_sync_transport", recording_factory)
    client = XAIResponsesSyncClient("offline-test-key")
    assert observations == ["factory:requests"]

    url = "https://api.x.ai/v1/responses"
    body = 'data: {"type":"response.output_text.delta","delta":"first"}\n\n'
    with requests_mock.Mocker(real_http=False) as http:
        http.post(url, text=body, headers={"Content-Type": "text/event-stream"})
        events = client.stream(model="grok-4.6")
        assert observations == ["factory:requests"]
        assert http.call_count == 0

        first = next(events)
        assert first.data == {"type": "response.output_text.delta", "delta": "first"}
        assert http.call_count == 1
        assert http.request_history[0].url == url
        assert observations == ["factory:requests", f"source:{url}"]
        events.close()


@pytest.mark.unit
def test_native_validation_precedence_and_parallel_choice_payload(xai_runtime):
    adapter = XAIAdapter(api_key="offline-test-key", model="grok-4.6")
    transport = RecordingTransport(_response("grok-4.6"))
    adapter._client._sync_transport = transport
    bad_tool = ToolSpec(name="tool", json_schema={"type": "object"})
    with pytest.raises(ValueError, match="temperature"):
        adapter.chat(
            messages=[UserMessage("hi")],
            temperature=4,
            tools=[bad_tool],
            json_schema={"type": "string", "enum": []},
            reasoning_level="invalid-level",
        )
    assert transport.requests == []
    with pytest.raises(InvalidToolSchemaError, match="requires a description"):
        adapter.chat(
            messages=[UserMessage("hi")],
            tools=[bad_tool],
            reasoning_level="invalid-level",
        )
    assert transport.requests == []
    with pytest.raises(JSONSchemaError):
        adapter.chat(
            messages=[UserMessage("hi")],
            json_schema={"type": "string", "enum": []},
            reasoning_level="invalid-level",
        )
    assert transport.requests == []

    tool = ToolSpec(name="tool", description="Does a thing", json_schema={"type": "object"})
    for choice, expected in (("auto", "auto"), ("none", "none"), ("any", "required"), ("tool", {"type": "function", "name": "tool"})):
        adapter.chat(
            messages=[UserMessage("hi")], tools=[tool], tool_choice=choice,
            parallel_tool_calls=False,
        )
        assert transport.requests[-1].payload["tool_choice"] == expected
        assert transport.requests[-1].payload["parallel_tool_calls"] is False


@pytest.mark.unit
def test_common_and_native_preparation_fail_before_pdf_upload(xai_runtime):
    adapter = XAIAdapter(api_key="offline-test-key", model="grok-4.6")
    transport = RecordingTransport(_response("grok-4.6"))
    adapter._client._sync_transport = transport
    document = DocumentPart(data=b"%PDF-1.7", media_type="application/pdf")

    with pytest.raises(JSONSchemaError):
        adapter.chat(
            messages=[UserMessage("summarize", files=[document])],
            json_schema={"type": "string", "enum": []},
        )

    assert transport.requests == []
    assert transport.multipart_requests == []

    with pytest.raises(JSONSchemaError):
        adapter.chat(
            messages=[UserMessage("summarize", files=[document])],
            json_schema={"type": "string", "pattern": r"\bword\b"},
        )
    assert transport.requests == []
    assert transport.multipart_requests == []

    with pytest.raises(LLMReasoningLevelError):
        adapter.chat(
            messages=[UserMessage("summarize", files=[document])],
            reasoning_level=True,
        )
    assert transport.requests == []
    assert transport.multipart_requests == []


@pytest.mark.unit
def test_sync_and_async_pdf_streams_stay_lazy_and_validate_buffer_first(
    xai_runtime,
    monkeypatch,
):
    adapter = XAIAdapter(api_key="offline-test-key", model="grok-4.6")
    transport = RecordingTransport(_response("grok-4.6"))
    adapter._client._sync_transport = transport
    document_message = [
        UserMessage("summarize", files=[DocumentPart(
            data=b"%PDF-1.7", media_type="application/pdf",
        )]),
    ]

    sync_stream = adapter.stream_chat(messages=document_message)
    sync_stream.close()
    assert transport.multipart_requests == []
    assert transport.requests == []

    invalid_sync_stream = adapter.stream_chat(messages=document_message, buffer_chars=0)
    with pytest.raises(ValueError, match="buffer_chars"):
        next(invalid_sync_stream)
    assert transport.multipart_requests == []
    assert transport.requests == []

    async_observations: list[str] = []

    async def multipart_request(
        url, *, headers, form, timeout, http_error_handler,
    ):
        async_observations.append("upload")
        return {"id": "unexpected-file"}

    def async_stream_request(
        url,
        *,
        headers,
        payload,
        timeout,
        http_error_handler,
        stream_error_handler,
    ):
        async_observations.append("stream-source")

        async def events():
            async_observations.append("stream-open")
            if False:
                yield SSEEvent()

        return events()

    monkeypatch.setattr(async_client_module, "async_multipart_request", multipart_request)
    monkeypatch.setattr(async_client_module, "async_stream_request", async_stream_request)

    async def check_async_boundaries():
        unconsumed = adapter.astream_chat(messages=document_message)
        await unconsumed.aclose()
        assert async_observations == []

        invalid = adapter.astream_chat(messages=document_message, buffer_chars=0)
        with pytest.raises(ValueError, match="buffer_chars"):
            await anext(invalid)
        await invalid.aclose()
        assert async_observations == []

    asyncio.run(check_async_boundaries())
    assert transport.multipart_requests == []
    assert transport.requests == []


@pytest.mark.unit
def test_native_no_terminal_eof_reconstructs_and_incomplete_envelope_wins(xai_runtime):
    adapter = XAIAdapter(api_key="offline-test-key", model="grok-4.6")
    adapter._client._sync_transport = RecordingTransport(
        _response("grok-4.6"),
        events=[
            _event(
                "response.created",
                {"response": {"id": "eof-id", "model": "grok-4.6", "status": "in_progress"}},
            ),
            _event("response.output_text.delta", {"delta": "natural eof"}),
        ],
    )
    completed: list[ChatResponse] = []
    assert list(adapter.stream_chat(messages=[UserMessage("hi")], on_done=completed.append)) == [
        "natural eof",
    ]
    assert completed[0].response_id == "eof-id"
    assert completed[0].content == "natural eof"
    # The native fallback retains the last response metadata, including its
    # nonterminal status, when the stream ends naturally without an envelope.
    assert completed[0].finish_reason == "in_progress"

    adapter._client._sync_transport = RecordingTransport(
        _response("grok-4.6"),
        events=[
            _event(
                "response.incomplete",
                {"response": {
                    "object": "response", "id": "partial-id", "model": "grok-4.6",
                    "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [],
                }},
            ),
        ],
    )
    partial: list[ChatResponse] = []
    assert list(adapter.stream_chat(messages=[UserMessage("hi")], on_done=partial.append)) == []
    assert partial[0].finish_reason == "incomplete"
    assert partial[0].response_id == "partial-id"
    assert partial[0].incomplete_reason == "max_output_tokens"


@pytest.mark.unit
def test_stream_final_usage_snapshot_wins_without_merge_and_keeps_last_valid_tick(xai_runtime):
    adapter = XAIAdapter(api_key="offline-test-key", model="grok-4.6")
    adapter._client._sync_transport = RecordingTransport(
        _response("grok-4.6"),
        events=[
            _event(
                "response.output_text.delta",
                {"delta": "priced", "usage": {
                    "input_tokens": 8, "output_tokens": 2, "total_tokens": 10,
                    "cost_in_usd_ticks": 123,
                }},
            ),
            _event(
                "response.output_text.delta",
                {"delta": " result", "usage": {"output_tokens": 7, "cost_in_usd_ticks": -1}},
            ),
            _event(
                "response.completed",
                {"response": {
                    "object": "response", "id": "usage-final", "model": "grok-4.6",
                    "status": "completed", "output": [{
                        "type": "message", "content": [{"type": "output_text", "text": "priced result"}],
                    }],
                    "usage": {"output_tokens": 9, "total_tokens": 9, "cost_in_usd_ticks": True},
                }},
            ),
        ],
    )
    completed: list[ChatResponse] = []

    assert list(adapter.stream_chat(messages=[UserMessage("hi")], on_done=completed.append)) == [
        "priced", " result",
    ]
    result = completed[0]
    assert result.usage is not None
    assert result.usage.input_tokens is None
    assert result.usage.output_tokens == 9
    assert result.usage.total_tokens == 9
    assert result.currency == "USD"
    assert result.cost_total == pytest.approx(123 / 10_000_000_000)
    assert result.cost_input is None
    assert result.cost_output is None

