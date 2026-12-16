from __future__ import annotations

from collections import UserDict
import asyncio
from dataclasses import MISSING, dataclass, field, fields
import inspect
import json
from pathlib import Path
import sys
from types import MethodType
from typing import Any

import httpx
import pytest

pytestmark = pytest.mark.unit

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.adapters.openai_compatible.adapter as core_adapter_module
from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
from llm_api_adapter.adapters.base_adapter import LLMAdapterBase
from llm_api_adapter.adapters.openai_compatible.responses.payloads import (
    _ResponsesPayloadMixin,
)
import llm_api_adapter_xai.adapter as xai_adapter_module
import llm_api_adapter.universal_adapter as universal_module
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    JSONSchemaError,
)
from llm_api_adapter.errors.config_errors import LLMReasoningLevelError
from llm_api_adapter.llm_registry.llm_registry import RegistrySpec
from llm_api_adapter.llms.httpx_transport import HttpxSyncTransport
from llm_api_adapter.llms.openai_compatible.async_client import OpenAICompatibleAsyncClient
from llm_api_adapter.llms.openai_compatible.sync_client import OpenAICompatibleSyncClient
from llm_api_adapter.llms.transports import (
    JSONResponse,
    SSEEvent,
    SyncTransport,
    TransportRequest,
)
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter.models.messages.chat_message import AIMessage, Messages, Prompt, UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart
from llm_api_adapter.models.tools import ToolCall
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter_xai.adapter import XAIAdapter
from llm_api_adapter_xai import documents as _documents
from llm_api_adapter_xai import streaming as _xai_streaming
import llm_api_adapter_xai.clients.sync_client as sync_module
import llm_api_adapter_xai.clients.async_client as async_module
from llm_api_adapter_xai.clients.async_client import XAIResponsesAsyncClient
from llm_api_adapter_xai.clients.sync_client import XAIResponsesSyncClient
from llm_api_adapter_xai.errors import XAI_ERROR_POLICY
from llm_api_adapter_xai.plugin import PLUGIN


@dataclass
class Source:
    events: list[SSEEvent]
    closed: int = 0
    close_error: BaseException | None = None
    _iterator: Any = field(init=False, default=None, repr=False)

    def __iter__(self) -> Source:
        self._iterator = iter(self.events)
        return self

    def __next__(self) -> SSEEvent:
        if self._iterator is None:
            self._iterator = iter(self.events)
        return next(self._iterator)

    def close(self) -> None:
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error


class AsyncSource:
    def __init__(self, events):
        self.events = iter(events)
        self.closed = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.events)
        except StopIteration:
            raise StopAsyncIteration

    async def aclose(self):
        self.closed += 1


@dataclass
class Transport(SyncTransport):
    response: Any = None
    source: Source | None = None
    requests: list[TransportRequest] = field(default_factory=list)

    def post_json(self, request, *, http_error_handler=None):
        self.requests.append(request)
        return JSONResponse(self.response)

    def post_sse(self, request, *, http_error_handler=None, stream_error_handler=None):
        self.requests.append(request)
        assert self.source is not None
        return self.source

    def post_multipart(self, request, form, *, http_error_handler=None):
        return JSONResponse({"id": "test-file"})


@pytest.fixture
def xai_runtime(monkeypatch):
    registry = RegistrySpec()
    assert PLUGIN.model_metadata is not None
    assert registry.register_organization_metadata(PLUGIN.model_metadata)
    providers = ServiceProviderRegistry()
    PLUGIN.register(providers)
    monkeypatch.setattr(universal_module, "LLM_REGISTRY", registry)
    monkeypatch.setattr(universal_module, "SERVICE_PROVIDER_REGISTRY", providers)
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", registry)
    return registry


def make_client(monkeypatch, transport: Transport, *, endpoint="https://x.ai/v1/responses", api_key="offline-key"):
    monkeypatch.setattr(sync_module, "create_sync_transport", lambda name: transport)
    client = XAIResponsesSyncClient(api_key, "requests", endpoint)
    client.error_rules = XAI_ERROR_POLICY
    return client


def test_direct_sync_stream_snapshots_nested_request_data_and_closes_opened_source(monkeypatch):
    source = Source([])
    transport = Transport(source=source)
    client = make_client(monkeypatch, transport)
    schema = {"type": "object", "properties": {"before": {"type": "string"}}}
    stream = client.stream_responses(
        "grok-test",
        input=[{"content": [{"text": "before"}]}],
        text={"format": {"schema": schema}},
    )

    schema["properties"] = {"after": {"type": "number"}}
    assert transport.requests == []
    assert source.closed == 0

    stream.close()
    assert transport.requests == []
    assert source.closed == 0

    schema["properties"] = {"before": {"type": "string"}}
    stream = client.stream_responses(
        "grok-test",
        input=[{"content": [{"text": "before"}]}],
        text={"format": {"schema": schema}},
    )
    schema["properties"] = {"after": {"type": "number"}}
    with pytest.raises(StopIteration):
        next(stream)
    request = transport.requests[0]
    assert request.payload["input"] == [{"content": [{"text": "before"}]}]
    assert request.payload["text"]["format"]["schema"]["properties"] == {
        "before": {"type": "string"}
    }
    assert source.closed == 1


def test_direct_async_stream_snapshots_nested_request_data_and_does_not_open_unread_source(
    monkeypatch,
):
    captured: list[dict[str, Any]] = []
    source = AsyncSource([])

    def stream_request(url, *, headers, payload, timeout=None, **kwargs):
        captured.append(payload)
        return source

    monkeypatch.setattr(async_module, "async_stream_request", stream_request)
    client = XAIResponsesAsyncClient("offline-key")
    schema = {"type": "object", "properties": {"before": {"type": "string"}}}
    stream = client.stream_responses(
        "grok-test",
        input=[{"content": [{"text": "before"}]}],
        text={"format": {"schema": schema}},
    )

    schema["properties"] = {"after": {"type": "number"}}
    assert captured == []
    assert source.closed == 0

    async def close_unread():
        await stream.aclose()

    asyncio.run(close_unread())
    assert captured == []
    assert source.closed == 0

    schema["properties"] = {"before": {"type": "string"}}
    stream = client.stream_responses(
        "grok-test",
        input=[{"content": [{"text": "before"}]}],
        text={"format": {"schema": schema}},
    )
    schema["properties"] = {"after": {"type": "number"}}

    async def exhaust():
        with pytest.raises(StopAsyncIteration):
            await anext(stream)

    asyncio.run(exhaust())
    assert captured[0]["input"] == [{"content": [{"text": "before"}]}]
    assert captured[0]["text"]["format"]["schema"]["properties"] == {
        "before": {"type": "string"}
    }
    assert source.closed == 1


def native_response(model="grok-4.7"):
    return {
        "object": "response",
        "id": "native-response",
        "model": model,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "done"}],
            },
        ],
        "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    }


def test_xai_sync_client_directly_owns_compatible_sync_execution(monkeypatch):
    assert issubclass(XAIResponsesSyncClient, OpenAICompatibleSyncClient)
    assert XAIResponsesSyncClient.complete is OpenAICompatibleSyncClient.complete
    assert tuple(item.name for item in fields(XAIResponsesSyncClient)) == (
        "api_key", "transport", "endpoint", "_sync_transport"
    )
    assert fields(XAIResponsesSyncClient)[1].default == "requests"
    assert fields(XAIResponsesSyncClient)[2].default == "https://api.x.ai/v1/responses"
    assert XAIResponsesSyncClient.endpoint == "https://api.x.ai/v1/responses"
    assert OpenAICompatibleSyncClient.__dataclass_fields__["endpoint"].default is MISSING
    assert tuple(item.type for item in fields(XAIResponsesSyncClient)) == (
        "str", "str", "str", "SyncTransport"
    )
    assert fields(XAIResponsesSyncClient)[3].default is MISSING
    assert XAIResponsesSyncClient.__match_args__ == ("api_key", "transport", "endpoint")
    assert XAIResponsesSyncClient.__dataclass_params__.init is True
    assert XAIResponsesSyncClient.__dataclass_params__.repr is False

    client = make_client(
        monkeypatch,
        Transport(response={"object": "response", "output": []}),
        endpoint="https://proxy.test/prefix/responses",
    )
    assert client.create(model="grok-test", temperature=0.3) == {
        "object": "response", "output": []
    }
    match client:
        case XAIResponsesSyncClient("offline-key", "requests", "https://proxy.test/prefix/responses"):
            pass
        case _:
            pytest.fail("native positional dataclass pattern did not match")
    request = client._sync_transport.requests[-1]
    assert request.url == "https://proxy.test/prefix/responses"
    assert request.payload == {"model": "grok-test", "temperature": 0.3}
    assert request.headers["Authorization"] == "Bearer offline-key"
    assert "offline-key" not in repr(client)
    peer = make_client(
        monkeypatch,
        Transport(response={"object": "response", "output": []}),
        endpoint="https://proxy.test/prefix/responses",
    )
    assert client == peer
    assert client != make_client(monkeypatch, Transport(), api_key="different-key")


def test_xai_async_client_directly_owns_compatible_async_execution(monkeypatch):
    assert XAIResponsesAsyncClient.__bases__ == (OpenAICompatibleAsyncClient,)
    assert XAIResponsesAsyncClient.complete is OpenAICompatibleAsyncClient.complete
    assert XAIResponsesAsyncClient.stream is not OpenAICompatibleAsyncClient.stream
    assert tuple(item.name for item in fields(XAIResponsesAsyncClient)) == (
        "api_key", "endpoint"
    )
    assert fields(XAIResponsesAsyncClient)[1].default == "https://api.x.ai/v1/responses"
    assert XAIResponsesAsyncClient.__match_args__ == ("api_key", "endpoint")
    assert XAIResponsesAsyncClient.__dataclass_params__.init is True
    assert XAIResponsesAsyncClient.__dataclass_params__.repr is False

    calls: list[tuple[str, object]] = []
    async def request(url, *, headers, payload, timeout=None, http_error_handler=None):
        calls.append(("request", payload))
        return {"object": "response", "output": []}

    monkeypatch.setattr(async_module, "async_request", request)
    client = XAIResponsesAsyncClient("offline-key", "https://proxy.test/prefix/responses")
    assert asyncio.run(client.create(model="grok-test", temperature=0.3)) == {
        "object": "response", "output": []
    }
    assert calls == [("request", {"model": "grok-test", "temperature": 0.3})]


def test_raw_responses_payload_precedence_matches_sync_and_async(monkeypatch):
    sync_source = Source([])
    sync_transport = Transport(
        response={"object": "response", "output": []},
        source=sync_source,
    )
    sync_client = make_client(monkeypatch, sync_transport)
    sync_client.responses("base-model", stream=True)
    sync_stream = sync_client.stream_responses(
        "base-model",
        stream=False,
        stream_options={"include_usage": False},
    )
    with pytest.raises(StopIteration):
        next(sync_stream)

    async_calls: list[tuple[str, dict[str, Any]]] = []
    async_source = AsyncSource([])

    async def async_request(
        url, *, headers, payload, timeout=None, http_error_handler=None
    ):
        async_calls.append(("completed", payload))
        return {"object": "response", "output": []}

    def async_stream_request(
        url, *, headers, payload, timeout=None,
        http_error_handler=None, stream_error_handler=None,
    ):
        async_calls.append(("stream", payload))
        return async_source

    monkeypatch.setattr(async_module, "async_request", async_request)
    monkeypatch.setattr(async_module, "async_stream_request", async_stream_request)
    async_client = XAIResponsesAsyncClient("offline-key")

    async def call_async():
        await async_client.responses("base-model", stream=True)
        stream = async_client.stream_responses(
            "base-model",
            stream=False,
            stream_options={"include_usage": False},
        )
        with pytest.raises(StopAsyncIteration):
            await anext(stream)

    expected_completed = {"model": "base-model", "stream": True}
    expected_stream = {
        "model": "base-model",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        asyncio.run(call_async())
        assert sync_transport.requests[0].payload == expected_completed
        assert sync_transport.requests[1].payload == expected_stream
        assert async_calls == [
            ("completed", expected_completed),
            ("stream", expected_stream),
        ]
        assert (
            sync_transport.requests[1].payload["stream_options"]
            is not async_calls[1][1]["stream_options"]
        )
    finally:
        sync_stream.close()
    assert sync_source.closed == 1
    assert async_source.closed == 1


def test_xai_async_client_initialization_never_constructs_sync_transport(monkeypatch):
    monkeypatch.setattr(
        sync_module,
        "create_sync_transport",
        lambda _: pytest.fail("async client constructed a sync transport"),
    )
    client = XAIResponsesAsyncClient("offline-key")
    assert client._sync_transport is None


def test_xai_adapter_uses_native_client_factories(monkeypatch, xai_runtime):
    transport = Transport()
    sync_calls = []
    async_calls = []
    create_sync_native = XAIResponsesSyncClient._create_native_client
    create_async_native = XAIResponsesAsyncClient._create_native_client

    def create_sync(cls, **kwargs):
        sync_calls.append(kwargs)
        return create_sync_native(**kwargs)

    def create_async(cls, **kwargs):
        async_calls.append(kwargs)
        return create_async_native(**kwargs)

    monkeypatch.setattr(
        sync_module,
        "create_sync_transport",
        lambda name: transport,
    )
    monkeypatch.setattr(
        XAIResponsesSyncClient,
        "_create_native_client",
        classmethod(create_sync),
    )
    monkeypatch.setattr(
        XAIResponsesAsyncClient,
        "_create_native_client",
        classmethod(create_async),
    )

    adapter = XAIAdapter(
        api_key="offline-key",
        model="grok-4.7",
        transport="httpx",
        endpoint="https://proxy.test/v1/responses",
    )

    assert sync_calls == [{
        "api_key": "offline-key",
        "transport": "httpx",
        "endpoint": "https://proxy.test/v1/responses",
    }]
    assert async_calls == [{
        "api_key": "offline-key",
        "endpoint": "https://proxy.test/v1/responses",
    }]
    assert adapter._client._sync_transport is transport
    assert adapter._async_client._sync_transport is None


@pytest.mark.parametrize("model", ["grok-4.7", "grok-4.6", "grok-4.5"])
def test_registered_async_facade_reaches_shared_engines_over_mocked_httpx(
    monkeypatch, xai_runtime, model
):
    calls: list[httpx.Request] = []
    responses = [
        httpx.Response(200, json=native_response(model)),
        httpx.Response(
            200,
            content=(
                'data: {"type":"response.output_text.delta","delta":"chunk"}\n\n'
                'data: [DONE]\n\n'
            ).encode(),
            headers={"content-type": "text/event-stream"},
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return responses.pop(0)

    original_client = httpx.AsyncClient

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    reached: list[tuple[str, object]] = []
    for name in ("complete", "stream", "_send_request", "_stream_request"):
        original = getattr(OpenAICompatibleAsyncClient, name)

        if name == "complete":
            async def wrapper(self, *args, _name=name, _original=original, **kwargs):
                reached.append((_name, self))
                return await _original(self, *args, **kwargs)
        else:
            def wrapper(self, *args, _name=name, _original=original, **kwargs):
                reached.append((_name, self))
                return _original(self, *args, **kwargs)

        monkeypatch.setattr(OpenAICompatibleAsyncClient, name, wrapper)

    facade = UniversalLLMAPIAdapter(
        organization="xai",
        model=model,
        api_key="offline-key",
    )
    client = facade.adapter._async_client
    endpoint = client.endpoint
    assert type(client).__bases__ == (OpenAICompatibleAsyncClient,)

    async def run():
        response = await facade.achat(
            messages=[{"role": "user", "content": "offline"}], timeout_s=3
        )
        visible = [
            text async for text in facade.astream_chat(
                messages=[{"role": "user", "content": "offline"}], timeout_s=4
            )
        ]
        return response, visible

    response, visible = asyncio.run(run())
    assert response.content == "done"
    assert visible == ["chunk"]
    assert {name for name, _ in reached} == {
        "complete", "stream", "_send_request", "_stream_request"
    }
    assert all(isinstance(instance, XAIResponsesAsyncClient) for _, instance in reached)
    assert [str(request.url) for request in calls] == [endpoint, endpoint]
    assert all(request.headers["authorization"] == "Bearer offline-key" for request in calls)
    assert json.loads(calls[0].content)["model"] == model
    assert json.loads(calls[1].content)["model"] == model
    assert json.loads(calls[1].content)["stream"] is True
    assert json.loads(calls[1].content)["stream_options"] == {
        "include_usage": True,
    }


@pytest.mark.parametrize(
    ("event", "error_type"),
    [
        (
            SSEEvent(event="response.failed", data={"response": {"error": {"code": "invalid_api_key", "message": "invalid api key"}}}),
            LLMAPIAuthorizationError,
        ),
        (
            SSEEvent(event=None, data={"type": "response.failed", "error": {"type": "server_error", "message": "request failed"}}),
            LLMAPIServerError,
        ),
        (
            SSEEvent(event="response.in_progress", data={"type": "response.failed", "error": {"type": "server_error", "message": "request failed"}}),
            LLMAPIServerError,
        ),
        (
            SSEEvent(event=None, data={"type": "response.failed", "code": "rate_limit_exceeded", "message": "request failed"}),
            LLMAPIRateLimitError,
        ),
        (SSEEvent(event="response.failed", data={"type": "response.failed"}), LLMAPIClientError),
    ],
)
def test_xai_async_client_maps_failed_response_and_closes_source_once(
    monkeypatch, event, error_type
):
    class AsyncSource:
        def __init__(self):
            self.events = iter([
                SSEEvent(event="response.output_text.delta", data={"type": "response.output_text.delta", "delta": "buffered"}),
                event,
            ])
            self.closed = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.events)
            except StopIteration:
                raise StopAsyncIteration

        async def aclose(self):
            self.closed += 1
            raise RuntimeError("cleanup failed")

    source = AsyncSource()
    calls: list[tuple[str, object]] = []

    def stream_request(url, *, headers, payload, timeout=None, http_error_handler=None, stream_error_handler=None):
        calls.append((url, payload))
        return source

    monkeypatch.setattr(async_module, "async_stream_request", stream_request)
    client = XAIResponsesAsyncClient("offline-key", "https://proxy.test/prefix/responses")
    client.error_rules = XAI_ERROR_POLICY
    stream = client.stream(model="grok-test", stream=False)
    assert calls == []

    async def consume():
        assert (await anext(stream)).data["delta"] == "buffered"
        assert calls[0][0] == "https://proxy.test/prefix/responses"
        assert calls[0][1]["stream"] is True
        assert calls[0][1]["stream_options"] == {"include_usage": True}
        with pytest.raises(error_type):
            await anext(stream)

    asyncio.run(consume())
    assert source.closed == 1


def test_xai_async_stream_propagates_cleanup_failure_on_explicit_close(monkeypatch):
    class AsyncSource:
        def __init__(self):
            self.closed = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            return SSEEvent(event="response.output_text.delta", data={"delta": "x"})

        async def aclose(self):
            self.closed += 1
            raise RuntimeError("source close failed")

    source = AsyncSource()
    monkeypatch.setattr(async_module, "async_stream_request", lambda *args, **kwargs: source)
    stream = XAIResponsesAsyncClient("offline-key").stream(model="grok-test")

    async def consume_then_close():
        await anext(stream)
        with pytest.raises(RuntimeError, match="source close failed"):
            await stream.aclose()

    asyncio.run(consume_then_close())
    assert source.closed == 1


def test_xai_async_stream_snapshots_url_handlers_and_helper_at_call_time(
    monkeypatch,
):
    key = "snapshot-async-key"
    replacement_key = "replacement-async-key"
    endpoint = "https://proxy.test/original/responses"
    replacement_endpoint = "https://proxy.test/replacement/responses"
    factory_calls: list[tuple[Any, ...]] = []
    core_urls: list[str] = []
    source_closed: list[int] = []
    failed = SSEEvent(
        event="response.failed",
        data={
            "response": {
                "error": {
                    "type": "server_error",
                    "message": f"provider phrase for {key}",
                }
            }
        },
    )

    class AsyncSource:
        def __init__(self):
            self.events = iter([
                SSEEvent(
                    event="response.output_text.delta",
                    data={"type": "response.output_text.delta", "delta": "buffered"},
                ),
                failed,
            ])

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.events)
            except StopIteration:
                raise StopAsyncIteration

        async def aclose(self):
            source_closed.append(1)

    source = AsyncSource()
    client = XAIResponsesAsyncClient(key, endpoint)
    client.error_rules = XAI_ERROR_POLICY
    formatter = lambda value: str(value).replace(
        "provider phrase", "safe snapshot detail"
    )
    client._set_diagnostic_formatter(formatter)
    original_headers = client._headers()

    def mutate_endpoint_while_reading_headers():
        client.endpoint = replacement_endpoint
        return original_headers

    client._headers = mutate_endpoint_while_reading_headers

    def original_helper(url, *, headers, payload, timeout=None,
                        http_error_handler=None, stream_error_handler=None):
        factory_calls.append((url, headers, http_error_handler, stream_error_handler))
        client.endpoint = replacement_endpoint
        client.api_key = replacement_key
        client._set_diagnostic_formatter(lambda value: "replacement formatter")
        monkeypatch.setattr(
            async_module,
            "async_stream_request",
            lambda *args, **kwargs: pytest.fail("stream helper was rebound"),
        )
        return source

    monkeypatch.setattr(async_module, "async_stream_request", original_helper)
    inherited_stream = OpenAICompatibleAsyncClient._stream_request

    def capture_inherited_url(self, url, payload, timeout=None):
        core_urls.append(url)
        return inherited_stream(self, url, payload, timeout)

    monkeypatch.setattr(
        OpenAICompatibleAsyncClient, "_stream_request", capture_inherited_url
    )
    stream = client.stream(model="grok-test")
    assert factory_calls == []
    assert core_urls == [endpoint]
    client.endpoint = replacement_endpoint
    client.api_key = replacement_key
    client._set_diagnostic_formatter(lambda value: "replacement formatter")
    monkeypatch.setattr(
        async_module,
        "async_stream_request",
        lambda *args, **kwargs: pytest.fail("stream helper was rebound before read"),
    )

    async def consume():
        assert (await anext(stream)).data["delta"] == "buffered"
        with pytest.raises(LLMAPIServerError) as failure:
            await anext(stream)
        assert "safe snapshot detail" in str(failure.value)
        assert key not in str(failure.value)
        assert replacement_key not in str(failure.value)

    asyncio.run(consume())
    assert factory_calls[0][0] == endpoint
    assert factory_calls[0][1]["Authorization"] == f"Bearer {key}"
    captured_handler = factory_calls[0][3]
    assert captured_handler.__self__ is not client
    assert captured_handler.__self__.api_key == key
    assert captured_handler.__self__._diagnostic_formatter is formatter
    assert core_urls == [endpoint]

    assert source_closed == [1]


@pytest.mark.parametrize("hook_scope", ["class", "instance"])
def test_xai_async_stream_preserves_selected_hook_until_first_read(
    monkeypatch,
    hook_scope,
):
    source = AsyncSource(
        [SSEEvent(event="response.output_text.delta", data={"delta": "captured"})]
    )
    hook_clients: list[Any] = []
    original_hook = XAIResponsesAsyncClient._get_async_stream_request

    def custom_hook(self, *args, **kwargs):
        hook_clients.append(self)
        return original_hook(self, *args, **kwargs)

    monkeypatch.setattr(async_module, "async_stream_request", lambda *args, **kwargs: source)
    client = XAIResponsesAsyncClient("snapshot-key")
    if hook_scope == "class":
        monkeypatch.setattr(XAIResponsesAsyncClient, "_get_async_stream_request", custom_hook)
    else:
        monkeypatch.setattr(
            client,
            "_get_async_stream_request",
            MethodType(custom_hook, client),
        )
    stream = client.stream(model="grok-test")
    assert hook_clients == []

    if hook_scope == "class":
        monkeypatch.setattr(
            XAIResponsesAsyncClient,
            "_get_async_stream_request",
            lambda *args, **kwargs: pytest.fail("async hook was rebound"),
        )
    else:
        monkeypatch.setattr(
            client,
            "_get_async_stream_request",
            MethodType(
                lambda self, *args, **kwargs: pytest.fail("async hook was rebound"),
                client,
            ),
        )

    async def consume():
        assert (await anext(stream)).data["delta"] == "captured"
        await stream.aclose()

    asyncio.run(consume())
    assert len(hook_clients) == 1
    assert hook_clients[0] is not client
    assert hook_clients[0].api_key == "snapshot-key"
    assert source.closed == 1


def test_registered_async_facade_failure_skips_pending_text_and_completion(
    monkeypatch, xai_runtime
):
    failed = SSEEvent(
        event="response.failed",
        data={
            "type": "response.failed",
            "response": {
                "error": {"type": "server_error", "message": "generation failed"}
            },
        },
    )

    class AsyncSource:
        def __init__(self):
            self.events = iter([
                SSEEvent(
                    event="response.output_text.delta",
                    data={"type": "response.output_text.delta", "delta": "pending"},
                ),
                failed,
            ])
            self.closed = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.events)
            except StopIteration:
                raise StopAsyncIteration

        async def aclose(self):
            self.closed += 1

    source = AsyncSource()

    def stream_request(*args, **kwargs):
        return source

    monkeypatch.setattr(async_module, "async_stream_request", stream_request)
    inherited_calls: list[object] = []
    inherited_stream = OpenAICompatibleAsyncClient._stream_request

    def record_inherited_stream(self, *args, **kwargs):
        inherited_calls.append(self)
        return inherited_stream(self, *args, **kwargs)

    monkeypatch.setattr(
        OpenAICompatibleAsyncClient, "_stream_request", record_inherited_stream
    )
    facade = UniversalLLMAPIAdapter(
        organization="xai", model="grok-4.7", api_key="offline-key"
    )
    done: list[Any] = []
    visible: list[str] = []

    async def consume():
        with pytest.raises(LLMAPIServerError):
            async for text in facade.astream_chat(
                messages=[{"role": "user", "content": "offline"}],
                on_done=done.append,
                buffer_chars=1024,
            ):
                visible.append(text)

    asyncio.run(consume())
    assert visible == []
    assert done == []
    assert source.closed == 1
    assert len(inherited_calls) == 1
    assert isinstance(inherited_calls[0], XAIResponsesAsyncClient)


@pytest.mark.parametrize(
    ("event", "error_type"),
    [
        (
            SSEEvent(event="response.failed", data={"response": {"error": {"code": "invalid_api_key", "message": "invalid api key"}}}),
            LLMAPIAuthorizationError,
        ),
        (
            SSEEvent(event=None, data={"type": "response.failed", "error": {"type": "server_error", "message": "request failed"}}),
            LLMAPIServerError,
        ),
        (
            SSEEvent(event="response.in_progress", data={"type": "response.failed", "error": {"type": "server_error", "message": "request failed"}}),
            LLMAPIServerError,
        ),
        (
            SSEEvent(event="response.failed", data={"type": "response.failed", "code": "invalid_api_key", "message": "invalid API key"}),
            LLMAPIAuthorizationError,
        ),
        (
            SSEEvent(event=None, data={"type": "response.failed", "code": "rate_limit_exceeded", "message": "request failed"}),
            LLMAPIRateLimitError,
        ),
        (
            SSEEvent(event="response.failed", data={"type": "response.failed"}),
            LLMAPIClientError,
        ),
    ],
)
def test_xai_sync_client_maps_failed_response_and_closes_source_once(monkeypatch, event, error_type):
    source = Source(
        [
            SSEEvent(event="response.output_text.delta", data={"type": "response.output_text.delta", "delta": "buffered"}),
            event,
        ],
        close_error=RuntimeError("cleanup failed"),
    )
    transport = Transport(source=source)
    client = make_client(monkeypatch, transport)
    stream = client.stream(model="grok-test", stream=True)
    assert len(transport.requests) == 0
    assert next(stream).data["delta"] == "buffered"
    with pytest.raises(error_type) as failure:
        next(stream)
    if event.data == {"type": "response.failed"}:
        assert "response.failed" not in str(failure.value)
    assert source.closed == 1
    assert transport.requests[-1].payload["stream"] is True
    assert transport.requests[-1].payload["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("invoke_transport_callback", [False, True])
def test_stream_failure_uses_invocation_snapshot_for_handlers_and_credentials(
    monkeypatch,
    invoke_transport_callback,
):
    original_key = "synthetic-invocation-key"
    replacement_key = "synthetic-later-key"
    event = SSEEvent(
        event="response.failed",
        data={
            "response": {
                "error": {
                    "type": "server_error",
                    "message": f"provider phrase for {original_key}",
                }
            }
        },
    )
    source = Source([event])
    replacement_transport = Transport(source=Source([]))
    clients_and_handlers: list[tuple[object, object]] = []

    class MutatingTransport(Transport):
        def post_sse(self, request, *, http_error_handler=None, stream_error_handler=None):
            self.requests.append(request)
            clients_and_handlers.append(
                (http_error_handler.__self__, stream_error_handler.__self__)
            )
            client.api_key = replacement_key
            client._set_diagnostic_formatter(
                lambda text: text.replace("provider phrase", "replacement formatter")
            )
            client._sync_transport = replacement_transport
            if invoke_transport_callback:
                stream_error_handler(event)
            return source

    transport = MutatingTransport()
    client = make_client(monkeypatch, transport, api_key=original_key)
    client._set_diagnostic_formatter(
        lambda text: text.replace("provider phrase", "snapshot formatter")
    )

    stream = client.stream(model="grok-test")
    assert transport.requests == []
    with pytest.raises(LLMAPIServerError) as failure:
        next(stream)

    assert transport.requests[0].headers["Authorization"] == f"Bearer {original_key}"
    http_handler_client, stream_handler_client = clients_and_handlers[0]
    assert http_handler_client is stream_handler_client
    assert http_handler_client is not client
    assert http_handler_client.api_key == original_key
    assert "snapshot formatter" in str(failure.value)
    assert "replacement formatter" not in str(failure.value)
    assert original_key not in str(failure.value)
    assert replacement_key not in str(failure.value)
    assert failure.value.provider_error is not None
    assert failure.value.provider_error.error_type == "server_error"
    assert original_key not in repr(failure.value.provider_error)
    assert source.closed == (0 if invoke_transport_callback else 1)


def test_xai_sync_stream_close_before_consumption_does_not_open_source(monkeypatch):
    source = Source([SSEEvent(event=None, data={"data": "unused"})])
    transport = Transport(source=source)
    client = make_client(monkeypatch, transport)
    stream = client.stream(model="grok-test")
    stream.close()
    stream.close()
    assert transport.requests == []
    assert source.closed == 0


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_xai_http_error_exposes_safe_independent_diagnostics_and_repr(mode):
    from types import SimpleNamespace

    actual_key = "synthetic/key+credential"
    request = SimpleNamespace(
        headers={"Authorization": f"Bearer {actual_key}"},
        url="https://gateway.example/responses?token=private",
    )
    response = SimpleNamespace(
        status_code=400,
        request=request,
        json=lambda: {
            "error": {
                "code": "synthetic%2Fkey%2Bcredential",
                "type": "unknown_provider_type",
                "message": (
                    "private detail https://gateway.example/responses?token=private"
                ),
            }
        },
    )
    error = SimpleNamespace(response=response, request=request)
    error.__str__ = lambda: "failure"
    client = (
        XAIResponsesSyncClient(actual_key)
        if mode == "sync"
        else XAIResponsesAsyncClient(actual_key)
    )
    client._set_diagnostic_formatter(
        lambda value: str(value).replace(
            "private detail", "invalid api key formatted detail"
        )
    )
    client.api_key = "later-replacement-key"

    with pytest.raises(LLMAPIClientError) as failure:
        client._handle_http_error(error)

    provider_error = failure.value.provider_error
    assert provider_error is not None
    assert provider_error.http_status == 400
    assert provider_error.code is None
    assert provider_error.error_type == "unknown_provider_type"
    assert failure.value.detail == (
        "private detail https://gateway.example/responses?token=private"
    )
    assert actual_key not in repr(failure.value)
    assert "later-replacement-key" not in repr(failure.value)
    assert "synthetic%2Fkey%2Bcredential" not in repr(failure.value)


@pytest.mark.unit
def test_xai_nested_stream_diagnostics_use_bound_request_key_after_rotation(
    monkeypatch,
):
    sent_key = "sent-test-value"
    client_key = "client-configured-value"
    replacement_key = "replacement-key"
    event = SSEEvent(
        event="response.failed",
        data={
            "response": {
                "error": {
                    "code": sent_key,
                    "type": sent_key,
                    "message": "provider phrase with client-configured-value",
                }
            }
        },
    )
    source = Source([event])

    class RotatingTransport(Transport):
        def post_sse(self, request, *, http_error_handler=None, stream_error_handler=None):
            self.requests.append(request)
            client.api_key = replacement_key
            client._set_diagnostic_formatter(lambda _value: "replacement formatter")
            return source

    client = make_client(monkeypatch, RotatingTransport(), api_key=client_key)
    client._headers = lambda: {"Authorization": f"Bearer {sent_key}"}
    client._set_diagnostic_formatter(
        lambda value: str(value).replace("provider phrase", "snapshot phrase")
    )

    stream = client.stream(model="grok-test")
    with pytest.raises(LLMAPIClientError) as failure:
        next(stream)

    assert source.closed == 1
    assert "snapshot phrase" in failure.value.detail
    assert "[REDACTED]" in failure.value.detail
    assert "replacement formatter" not in failure.value.detail
    assert failure.value.provider_error is not None
    assert failure.value.provider_error.code is None
    assert failure.value.provider_error.error_type is None
    assert sent_key not in repr(failure.value.provider_error)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("use_caller_rule", [False, True])
def test_xai_facade_custom_source_snapshots_headers_and_formatter(
    monkeypatch, xai_runtime, mode, use_caller_rule
):
    sent_key = "request-only-fixture"
    adapter_key = "facade/configured-key"
    source_closes: list[str] = []
    observed_headers: list[dict[str, str]] = []
    deltas: list[str] = []
    completed: list[Any] = []
    facade = UniversalLLMAPIAdapter(
        organization="xai",
        model="grok-4.7",
        api_key=adapter_key,
        error_rules=(
            (LLMAPIRateLimitError.rule(codes=(sent_key,)),)
            if use_caller_rule
            else None
        ),
    )
    def overridden_formatter(self, value):
        formatted = OpenAICompatibleSyncClient._format_diagnostic(self, value)
        return formatted.replace("private-label", "[MASKED]")

    monkeypatch.setattr(XAIResponsesSyncClient, "_format_diagnostic", overridden_formatter)
    monkeypatch.setattr(XAIResponsesAsyncClient, "_format_diagnostic", overridden_formatter)
    native = facade.adapter._client if mode == "sync" else facade.adapter._async_client
    native._headers = lambda: {"Authorization": f"Bearer {sent_key}"}
    native._set_diagnostic_formatter(
        lambda value: str(value).replace("provider phrase", "snapshot phrase")
    )

    events = [
        SSEEvent(
            event="response.output_text.delta",
            data={"type": "response.output_text.delta", "delta": "visible"},
        ),
        SSEEvent(
            event="response.failed",
            data={
                "response": {
                    "error": {
                        "code": sent_key,
                        "type": "facade%2fconfigured-key",
                        "message": f"provider phrase private-label for {adapter_key}",
                    }
                }
            },
        ),
    ]

    def rotate(self, **_kwargs):
        observed_headers.append(dict(self._headers()))
        if mode == "sync":
            def source():
                try:
                    yield events[0]
                    self.api_key = "later-key"
                    self._set_diagnostic_formatter(
                        lambda _value: "replacement formatter"
                    )
                    yield events[1]
                finally:
                    source_closes.append("sync")

            return source()

        async def async_source():
            try:
                yield events[0]
                self.api_key = "later-key"
                self._set_diagnostic_formatter(
                    lambda _value: "replacement formatter"
                )
                yield events[1]
            finally:
                source_closes.append("async")

        return async_source()

    client_type = (
        XAIResponsesSyncClient if mode == "sync" else XAIResponsesAsyncClient
    )
    monkeypatch.setattr(client_type, "stream", rotate)

    expected_error = LLMAPIRateLimitError if use_caller_rule else LLMAPIClientError
    if mode == "sync":
        with pytest.raises(expected_error) as failure:
            list(
                facade.stream_chat(
                    messages=[UserMessage("offline")],
                    on_delta=deltas.append,
                    on_done=completed.append,
                )
            )
        error = failure.value
    else:
        async def consume():
            with pytest.raises(expected_error) as captured:
                async for _ in facade.astream_chat(
                    messages=[UserMessage("offline")],
                    on_delta=deltas.append,
                    on_done=completed.append,
                ):
                    pass
            return captured.value

        error = asyncio.run(consume())

    assert observed_headers == [{"Authorization": f"Bearer {sent_key}"}]
    assert deltas == ["visible"]
    assert completed == []
    assert source_closes == [mode]
    assert error.provider_error is not None
    assert error.provider_error.code is None
    assert error.provider_error.error_type is None
    assert "snapshot phrase" in error.detail
    assert "[MASKED]" in error.detail
    assert "[REDACTED]" in error.detail
    assert "replacement formatter" not in error.detail
    assert sent_key not in repr(error.provider_error)
    assert adapter_key not in repr(error.provider_error)


def test_xai_stream_factory_failures_are_raised_on_first_read(monkeypatch):
    sync_calls: list[int] = []

    class FailingTransport(Transport):
        def post_sse(self, request, *, http_error_handler=None, stream_error_handler=None):
            sync_calls.append(1)
            raise RuntimeError("sync source factory failed")

    sync_client = make_client(monkeypatch, FailingTransport())
    sync_stream = sync_client.stream(model="grok-test")
    assert sync_calls == []
    with pytest.raises(RuntimeError, match="sync source factory failed"):
        next(sync_stream)
    assert sync_calls == [1]

    async_calls: list[int] = []

    def failing_async_factory(*args, **kwargs):
        async_calls.append(1)
        raise RuntimeError("async source factory failed")

    monkeypatch.setattr(async_module, "async_stream_request", failing_async_factory)
    async_stream = XAIResponsesAsyncClient("offline-key").stream(model="grok-test")
    assert async_calls == []

    async def read_async():
        with pytest.raises(RuntimeError, match="async source factory failed"):
            await anext(async_stream)

    asyncio.run(read_async())
    assert async_calls == [1]


def test_xai_sync_stream_normal_and_early_close_forward_source_once(monkeypatch):
    exhausted_source = Source([SSEEvent(event=None, data={"value": 1})])
    exhausted_client = make_client(monkeypatch, Transport(source=exhausted_source))
    assert len(list(exhausted_client.stream(model="grok-test"))) == 1
    assert exhausted_source.closed == 1

    early_source = Source([
        SSEEvent(event=None, data={"value": 1}),
        SSEEvent(event=None, data={"value": 2}),
    ])
    early_client = make_client(monkeypatch, Transport(source=early_source))
    early_stream = early_client.stream(model="grok-test")
    next(early_stream)
    early_stream.close()
    assert early_source.closed == 1


@pytest.mark.parametrize(
    "event",
    [
        SSEEvent(
            event="response.failed",
            data={"response": {"error": {"type": "server_error", "message": {"private_data": "private-marker", "credential": "offline-key"}}}},
        ),
        SSEEvent(
            event="response.failed",
            data={"type": "response.failed", "error": {"type": "server_error", "detail": ["private-marker", "offline-key"]}},
        ),
    ],
)
def test_malformed_response_failed_details_use_safe_public_fallback(monkeypatch, event):
    client = make_client(monkeypatch, Transport(source=Source([event])))
    stream = client.stream(model="grok-test")
    with pytest.raises(LLMAPIServerError) as failure:
        next(stream)
    assert "private-marker" not in str(failure.value)
    assert "offline-key" not in str(failure.value)
    assert "xAI Responses stream failed" in str(failure.value)


def test_response_failed_string_detail_redacts_configured_key(monkeypatch):
    key = "synthetic-configured-key"
    event = SSEEvent(
        event="response.failed",
        data={"response": {"error": {"type": "server_error", "message": f"temporary issue for {key}"}}},
    )
    client = make_client(monkeypatch, Transport(source=Source([event])), api_key=key)
    with pytest.raises(LLMAPIServerError) as failure:
        next(client.stream(model="grok-test"))
    assert "temporary issue" in str(failure.value)
    assert key not in str(failure.value)


def test_response_failed_string_detail_uses_existing_formatter(monkeypatch):
    event = SSEEvent(
        event="response.failed",
        data={"error": {"type": "server_error", "message": "private explanation"}},
    )
    client = make_client(monkeypatch, Transport(source=Source([event])))
    client._set_diagnostic_formatter(lambda text: text.replace("private explanation", "safe explanation"))
    with pytest.raises(LLMAPIServerError) as failure:
        next(client.stream(model="grok-test"))
    assert "safe explanation" in str(failure.value)
    assert "private explanation" not in str(failure.value)


def test_consumer_error_identity_survives_source_cleanup_failure(monkeypatch):
    source = Source(
        [SSEEvent(event=None, data={"value": 1})],
        close_error=RuntimeError("close failed"),
    )
    stream = make_client(monkeypatch, Transport(source=source)).stream(model="grok-test")
    next(stream)
    consumer_error = ValueError("consumer failed")
    try:
        raise consumer_error
    except ValueError as error:
        stream.close()
        assert error is consumer_error
    assert source.closed == 1


def test_current_registered_facade_skips_failed_stream_finalization(monkeypatch, xai_runtime):
    failed = SSEEvent(
        event="response.failed",
        data={"type": "response.failed", "response": {"error": {"type": "server_error", "message": "generation failed"}}},
    )
    source = Source(
        [
            SSEEvent(event="response.output_text.delta", data={"type": "response.output_text.delta", "delta": "pending"}),
            failed,
        ],
        close_error=RuntimeError("cleanup failed"),
    )
    transport = Transport(source=source)
    monkeypatch.setattr(sync_module, "create_sync_transport", lambda name: transport)
    facade = UniversalLLMAPIAdapter(
        organization="xai", model="grok-4.7", api_key="offline-key"
    )
    done: list[Any] = []
    visible: list[str] = []
    with pytest.raises(LLMAPIServerError):
        visible.extend(
            facade.stream_chat(
                messages=[{"role": "user", "content": "offline"}],
                on_done=done.append,
                buffer_chars=1024,
            )
        )
    assert visible == []
    assert done == []
    assert source.closed == 1


def test_xai_factory_results_use_core_generation_operations(xai_runtime):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    sync_client = adapter._create_sync_client()
    async_client = adapter._create_async_client()

    assert sync_client._generate.__func__ is OpenAICompatibleSyncClient._generate
    assert (
        sync_client._generate_stream.__func__
        is OpenAICompatibleSyncClient._generate_stream
    )
    assert (
        async_client._generate.__func__
        is OpenAICompatibleAsyncClient._generate
    )
    assert (
        async_client._generate_stream.__func__
        is OpenAICompatibleAsyncClient._generate_stream
    )


@pytest.mark.parametrize("model", ["grok-4.7", "grok-4.6", "grok-4.5"])
def test_registered_native_client_reaches_inherited_sync_engines(
    monkeypatch, xai_runtime, model
):
    source = Source(
        [
            SSEEvent(event="response.output_text.delta", data={"type": "response.output_text.delta", "delta": "done"}),
            SSEEvent(
                event="response.completed",
                data={"type": "response.completed", "response": native_response(model)},
            ),
        ]
    )
    transport = Transport(response=native_response(model), source=source)
    monkeypatch.setattr(sync_module, "create_sync_transport", lambda name: transport)
    calls: list[tuple[str, object]] = []

    def instrument(name: str):
        original = getattr(OpenAICompatibleSyncClient, name)

        def wrapper(self, *args, **kwargs):
            calls.append((name, self))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(OpenAICompatibleSyncClient, name, wrapper)

    for method in ("complete", "stream", "_send_request", "_stream_request"):
        instrument(method)

    facade = UniversalLLMAPIAdapter(
        organization="xai", model=model, api_key="offline-key"
    )
    native = facade.adapter._client
    assert type(native).__bases__ == (OpenAICompatibleSyncClient,)
    assert facade.chat(messages=[{"role": "user", "content": "offline"}]).content == "done"
    assert list(facade.stream_chat(messages=[{"role": "user", "content": "offline"}])) == ["done"]
    reached = [(name, client) for name, client in calls]
    stream_clients = [client for name, client in reached if name == "stream"]
    assert len(stream_clients) == 1
    stream_client = stream_clients[0]
    assert type(stream_client) is type(native)
    assert stream_client is not native
    assert stream_client.api_key == native.api_key
    assert stream_client.endpoint == native.endpoint
    completed_clients = [
        client
        for name, client in reached
        if name in {"complete", "_send_request"}
    ]
    assert len(completed_clients) == 2
    assert all(type(client) is type(native) for client in completed_clients)
    assert all(client.api_key == native.api_key for client in completed_clients)
    assert all(client.endpoint == native.endpoint for client in completed_clients)
    stream_engine_clients = [
        client for name, client in reached if name == "_stream_request"
    ]
    assert len(stream_engine_clients) == 1
    stream_engine_client = stream_engine_clients[0]
    assert type(stream_engine_client) is type(native)
    assert stream_engine_client.api_key == native.api_key
    assert stream_engine_client.endpoint == native.endpoint
    assert [request.url for request in transport.requests] == [
        "https://api.x.ai/v1/responses",
        "https://api.x.ai/v1/responses",
    ]
    assert transport.requests[0].payload["model"] == model
    assert "store" not in transport.requests[0].payload
    assert transport.requests[1].payload["stream"] is True
    assert transport.requests[1].payload["stream_options"] == {"include_usage": True}
    assert source.closed == 1


def test_xai_stream_entry_points_are_inherited():
    assert XAIAdapter.stream_chat is OpenAICompatibleAdapter.stream_chat
    assert XAIAdapter._astream_chat is OpenAICompatibleAdapter._astream_chat
    assert inspect.isasyncgenfunction(XAIAdapter.astream_chat)


@pytest.mark.parametrize(
    ("event", "error_type"),
    [
        (
            SSEEvent(
                event="response.failed",
                data={"response": {"error": {"code": "invalid_api_key", "message": "invalid API key"}}},
            ),
            LLMAPIAuthorizationError,
        ),
        (
            SSEEvent(
                event=None,
                data={"type": "response.failed", "error": {"type": "server_error", "message": "request failed"}},
            ),
            LLMAPIServerError,
        ),
        (
            SSEEvent(
                event=None,
                data=UserDict(
                    {"type": "response.failed", "error": {"type": "server_error", "message": "request failed"}}
                ),
            ),
            LLMAPIServerError,
        ),
    ],
)
def test_registered_sync_custom_source_maps_failed_without_finalizing(
    monkeypatch, xai_runtime, event, error_type
):
    source = Source(
        [
            SSEEvent(
                event="response.output_text.delta",
                data={"type": "response.output_text.delta", "delta": "pending"},
            ),
            event,
        ],
        close_error=RuntimeError("cleanup failed"),
    )
    monkeypatch.setattr(
        XAIResponsesSyncClient,
        "stream",
        lambda self, **kwargs: source,
    )
    facade = UniversalLLMAPIAdapter(
        organization="xai", model="grok-4.7", api_key="offline-key"
    )
    visible: list[str] = []
    done: list[object] = []
    with pytest.raises(error_type):
        visible.extend(
            facade.stream_chat(
                messages=[{"role": "user", "content": "offline"}],
                buffer_chars=1024,
                on_done=done.append,
            )
        )
    assert visible == []
    assert done == []
    assert source.closed == 1


def test_registered_async_custom_source_maps_failed_without_finalizing(
    monkeypatch, xai_runtime
):
    failed = SSEEvent(
        event=None,
        data={
            "type": "response.failed",
            "error": {"type": "server_error", "message": "request failed"},
        },
    )

    class AsyncSource:
        def __init__(self):
            self.events = iter(
                [
                    SSEEvent(
                        event="response.output_text.delta",
                        data={"type": "response.output_text.delta", "delta": "pending"},
                    ),
                    failed,
                ]
            )
            self.closed = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.events)
            except StopIteration:
                raise StopAsyncIteration

        async def aclose(self):
            self.closed += 1
            raise RuntimeError("cleanup failed")

    source = AsyncSource()
    monkeypatch.setattr(
        XAIResponsesAsyncClient,
        "stream",
        lambda self, **kwargs: source,
    )
    facade = UniversalLLMAPIAdapter(
        organization="xai", model="grok-4.7", api_key="offline-key"
    )
    visible: list[str] = []
    done: list[object] = []

    async def consume():
        with pytest.raises(LLMAPIServerError):
            async for text in facade.astream_chat(
                messages=[{"role": "user", "content": "offline"}],
                buffer_chars=1024,
                on_done=done.append,
            ):
                visible.append(text)

    asyncio.run(consume())
    assert visible == []
    assert done == []
    assert source.closed == 1


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_custom_source_payload_failure_type_overrides_unrelated_event_name(
    monkeypatch, xai_runtime, mode
):
    failed = SSEEvent(
        event="response.in_progress",
        data={
            "type": "response.failed",
            "error": {"type": "server_error", "message": "synthetic failure"},
        },
    )
    events = [
        SSEEvent(
            event="response.output_text.delta",
            data={"type": "response.output_text.delta", "delta": "pending"},
        ),
        failed,
    ]
    source = Source(events)
    async_source = AsyncSource(events)
    if mode == "sync":
        monkeypatch.setattr(
            XAIResponsesSyncClient, "stream", lambda self, **kwargs: source
        )
    else:
        monkeypatch.setattr(
            XAIResponsesAsyncClient, "stream", lambda self, **kwargs: async_source
        )

    facade = UniversalLLMAPIAdapter(
        organization="xai", model="grok-4.7", api_key="offline-key"
    )
    visible: list[str] = []
    completed: list[Any] = []

    if mode == "sync":
        with pytest.raises(LLMAPIServerError):
            visible.extend(
                facade.stream_chat(
                    messages=[{"role": "user", "content": "offline"}],
                    buffer_chars=1024,
                    on_done=completed.append,
                )
            )
        closed = source.closed
    else:
        async def consume():
            with pytest.raises(LLMAPIServerError):
                async for text in facade.astream_chat(
                    messages=[{"role": "user", "content": "offline"}],
                    buffer_chars=1024,
                    on_done=completed.append,
                ):
                    visible.append(text)

        asyncio.run(consume())
        closed = async_source.closed

    assert visible == []
    assert completed == []
    assert closed == 1


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_custom_source_flat_failed_error_code_keeps_public_mapping(
    monkeypatch, xai_runtime, mode
):
    failed = SSEEvent(
        event=None,
        data={
            "type": "response.failed",
            "code": "rate_limit_exceeded",
            "message": "synthetic limit",
        },
    )
    source = Source([failed])
    async_source = AsyncSource([failed])
    if mode == "sync":
        monkeypatch.setattr(
            XAIResponsesSyncClient, "stream", lambda self, **kwargs: source
        )
    else:
        monkeypatch.setattr(
            XAIResponsesAsyncClient, "stream", lambda self, **kwargs: async_source
        )

    facade = UniversalLLMAPIAdapter(
        organization="xai", model="grok-4.7", api_key="offline-key"
    )
    if mode == "sync":
        with pytest.raises(LLMAPIRateLimitError) as failure:
            list(facade.stream_chat(messages=[{"role": "user", "content": "offline"}]))
        assert source.closed == 1
        assert failure.value.provider_error is not None
        assert failure.value.provider_error.code == "rate_limit_exceeded"
        assert failure.value.provider_error.error_type is None
    else:
        async def consume():
            with pytest.raises(LLMAPIRateLimitError) as failure:
                async for _ in facade.astream_chat(
                    messages=[{"role": "user", "content": "offline"}]
                ):
                    pass
            assert failure.value.provider_error is not None
            assert failure.value.provider_error.code == "rate_limit_exceeded"
            assert failure.value.provider_error.error_type is None

        asyncio.run(consume())
        assert async_source.closed == 1


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "response",
    [
        {
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "done"}]}
            ],
            "usage": UserDict(
                {"input_tokens": 4, "output_tokens": 2, "cost_in_usd_ticks": 7}
            ),
        },
        {
            "object": "provider_response",
            "status": "provider_custom_status",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "done"}]}
            ],
            "usage": UserDict(
                {"input_tokens": 4, "output_tokens": 2, "cost_in_usd_ticks": 7}
            ),
        },
        {
            "usage": UserDict(
                {"input_tokens": 4, "output_tokens": 2, "cost_in_usd_ticks": 7}
            ),
        },
    ],
)
def test_native_stream_finalization_keeps_native_envelope_and_mapping_usage(
    monkeypatch, xai_runtime, mode, response
):
    source = Source(
        [
            SSEEvent(
                event="response.completed",
                data={"type": "response.completed", "response": response},
            )
        ]
    )
    async_source = AsyncSource(
        [
            SSEEvent(
                event="response.completed",
                data={"type": "response.completed", "response": response},
            )
        ]
    )
    monkeypatch.setattr(
        XAIResponsesSyncClient,
        "stream",
        lambda self, **kwargs: source,
    )
    monkeypatch.setattr(
        XAIResponsesAsyncClient,
        "stream",
        lambda self, **kwargs: async_source,
    )
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    completed: list[Any] = []

    if mode == "sync":
        list(
            adapter.stream_chat(
                messages=[UserMessage("offline")],
                on_done=completed.append,
            )
        )
    else:
        async def consume():
            async for _ in adapter.astream_chat(
                messages=[UserMessage("offline")],
                on_done=completed.append,
            ):
                pass

        asyncio.run(consume())

    assert len(completed) == 1
    result = completed[0]
    if response.get("output"):
        assert result.content == "done"
    else:
        assert result.content is None
    assert result.usage.input_tokens == 4
    assert result.usage.output_tokens == 2
    assert result.usage.total_tokens == 6
    assert result.cost_total == pytest.approx(7 / 10_000_000_000)
    assert "_xai_reported_cost_receipt" not in result.__dict__


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_native_capture_reaches_inherited_responses_reasoning_handler(
    monkeypatch, xai_runtime, mode
):
    reasoning = SSEEvent(
        event="response.reasoning_text.delta",
        data={"type": "response.reasoning_text.delta", "delta": "private"},
    )
    source = Source(
        [reasoning, SSEEvent(event="response.completed", data={"response": native_response()})]
    )
    async_source = AsyncSource(
        [reasoning, SSEEvent(event="response.completed", data={"response": native_response()})]
    )
    monkeypatch.setattr(XAIResponsesSyncClient, "stream", lambda self, **kwargs: source)
    monkeypatch.setattr(XAIResponsesAsyncClient, "stream", lambda self, **kwargs: async_source)
    calls: list[str] = []
    callbacks: list[str] = []
    sync_handler = OpenAICompatibleAdapter._handle_responses_reasoning_delta
    async_handler = OpenAICompatibleAdapter._handle_responses_reasoning_delta_async

    def sync_wrapper(self, *args, **kwargs):
        calls.append("sync")
        return sync_handler(self, *args, **kwargs)

    async def async_wrapper(self, *args, **kwargs):
        calls.append("async")
        return await async_handler(self, *args, **kwargs)

    monkeypatch.setattr(OpenAICompatibleAdapter, "_handle_responses_reasoning_delta", sync_wrapper)
    monkeypatch.setattr(OpenAICompatibleAdapter, "_handle_responses_reasoning_delta_async", async_wrapper)
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")

    if mode == "sync":
        list(
            adapter.stream_chat(
                messages=[UserMessage("offline")],
                capture_reasoning=True,
                on_reasoning=lambda event: callbacks.append(event.text),
            )
        )
    else:
        async def on_reasoning(event):
            callbacks.append(event.text)

        async def consume():
            async for _ in adapter.astream_chat(
                messages=[UserMessage("offline")],
                capture_reasoning=True,
                on_reasoning=on_reasoning,
            ):
                pass

        asyncio.run(consume())

    assert calls == [mode]
    assert callbacks == ["private"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_native_reasoning_callback_precedes_malformed_usage_error(
    monkeypatch, xai_runtime, mode
):
    source = Source(
        [
            SSEEvent(
                event="response.reasoning_text.delta",
                data={
                    "type": "response.reasoning_text.delta",
                    "delta": "private",
                    "usage": {
                        "input_tokens": 4,
                        "output_tokens": 2,
                        "input_tokens_details": {"cached_tokens": True},
                    },
                },
            )
        ]
    )
    monkeypatch.setattr(XAIResponsesSyncClient, "stream", lambda self, **kwargs: source)
    async_source = AsyncSource(list(source.events))
    monkeypatch.setattr(XAIResponsesAsyncClient, "stream", lambda self, **kwargs: async_source)
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    callback_error = ValueError("caller callback failed")

    if mode == "sync":
        def on_reasoning(_event):
            raise callback_error

        with pytest.raises(ValueError) as failure:
            list(
                adapter.stream_chat(
                    messages=[UserMessage("offline")],
                    capture_reasoning=True,
                    on_reasoning=on_reasoning,
                )
            )
    else:
        async def on_reasoning(_event):
            raise callback_error

        async def consume():
            with pytest.raises(ValueError) as failure:
                async for _ in adapter.astream_chat(
                    messages=[UserMessage("offline")],
                    capture_reasoning=True,
                    on_reasoning=on_reasoning,
                ):
                    pass
            return failure.value

        observed = asyncio.run(consume())
        assert observed is callback_error
        return
    assert failure.value is callback_error


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_reasoning_callback_error_identity_survives_source_close_failure(
    monkeypatch, xai_runtime, mode
):
    events = [
        SSEEvent(
            event="response.output_text.delta",
            data={"type": "response.output_text.delta", "delta": "pending"},
        ),
        SSEEvent(
            event="response.reasoning_text.delta",
            data={"type": "response.reasoning_text.delta", "delta": "private"},
        ),
    ]
    source = Source(events, close_error=RuntimeError("source close failed"))

    class CloseFailingAsyncSource(AsyncSource):
        async def aclose(self):
            self.closed += 1
            raise RuntimeError("source close failed")

    async_source = CloseFailingAsyncSource(events)
    if mode == "sync":
        monkeypatch.setattr(
            XAIResponsesSyncClient, "stream", lambda self, **kwargs: source
        )
    else:
        monkeypatch.setattr(
            XAIResponsesAsyncClient, "stream", lambda self, **kwargs: async_source
        )

    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    callback_error = ValueError("caller reasoning callback failed")
    visible: list[str] = []
    completed: list[Any] = []

    if mode == "sync":
        def on_reasoning(_event):
            raise callback_error

        with pytest.raises(ValueError) as failure:
            visible.extend(
                adapter.stream_chat(
                    messages=[UserMessage("offline")],
                    buffer_chars=1024,
                    capture_reasoning=True,
                    on_reasoning=on_reasoning,
                    on_done=completed.append,
                )
            )
        assert source.closed == 1
    else:
        async def on_reasoning(_event):
            raise callback_error

        async def consume():
            with pytest.raises(ValueError) as failure:
                async for text in adapter.astream_chat(
                    messages=[UserMessage("offline")],
                    buffer_chars=1024,
                    capture_reasoning=True,
                    on_reasoning=on_reasoning,
                    on_done=completed.append,
                ):
                    visible.append(text)
            return failure.value

        observed_error = asyncio.run(consume())
        assert observed_error is callback_error
        assert async_source.closed == 1
    if mode == "sync":
        assert failure.value is callback_error
    assert visible == []
    assert completed == []


def test_async_reasoning_callback_cancellation_survives_source_close_failure(
    monkeypatch, xai_runtime
):
    class CloseFailingAsyncSource(AsyncSource):
        async def aclose(self):
            self.closed += 1
            raise RuntimeError("source close failed")

    source = CloseFailingAsyncSource(
        [
            SSEEvent(
                event="response.output_text.delta",
                data={"type": "response.output_text.delta", "delta": "pending"},
            ),
            SSEEvent(
                event="response.reasoning_text.delta",
                data={"type": "response.reasoning_text.delta", "delta": "private"},
            ),
        ]
    )
    monkeypatch.setattr(
        XAIResponsesAsyncClient, "stream", lambda self, **kwargs: source
    )
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    callback_started = asyncio.Event()
    visible: list[str] = []
    completed: list[Any] = []

    async def on_reasoning(_event):
        callback_started.set()
        await asyncio.Event().wait()

    async def consume():
        async for text in adapter.astream_chat(
            messages=[UserMessage("offline")],
            buffer_chars=1024,
            capture_reasoning=True,
            on_reasoning=on_reasoning,
            on_done=completed.append,
        ):
            visible.append(text)

    async def exercise():
        task = asyncio.create_task(consume())
        await asyncio.wait_for(callback_started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert source.closed == 1
        assert visible == []
        assert completed == []

    asyncio.run(exercise())
    assert source.closed == 1
    assert visible == []
    assert completed == []


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_reasoning_callback_reentrant_streams_keep_observations_isolated(
    monkeypatch, xai_runtime, mode
):
    def events(label):
        return [
            SSEEvent(
                event="response.reasoning_summary_text.delta",
                data={
                    "type": "response.reasoning_summary_text.delta",
                    "delta": f"{label}-reasoning",
                },
            ),
            SSEEvent(
                event="response.output_text.delta",
                data={
                    "type": "response.output_text.delta",
                    "delta": f"{label}-visible",
                },
            ),
            SSEEvent(
                event="response.completed",
                data={
                    "type": "response.completed",
                    "response": {
                        "object": "response",
                        "id": f"{label}-response",
                        "model": "grok-4.7",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {"type": "output_text", "text": f"{label}-visible"}
                                ],
                            }
                        ],
                    },
                },
            ),
        ]

    sources = [Source(events("outer")), Source(events("inner"))]
    async_sources = [AsyncSource(events("outer")), AsyncSource(events("inner"))]
    if mode == "sync":
        monkeypatch.setattr(
            XAIResponsesSyncClient,
            "stream",
            lambda self, **kwargs: sources.pop(0),
        )
    else:
        monkeypatch.setattr(
            XAIResponsesAsyncClient,
            "stream",
            lambda self, **kwargs: async_sources.pop(0),
        )

    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    observed_events: list[tuple[SSEEvent, int]] = []
    observe = _xai_streaming._observe_native_snapshot

    def record_observation(event, state, **kwargs):
        source_event = getattr(event, "source_event", event)
        observed_events.append((source_event, id(state)))
        return observe(event, state, **kwargs)

    monkeypatch.setattr(_xai_streaming, "_observe_native_snapshot", record_observation)
    reasoning: list[str] = []
    visible: list[str] = []
    completed: list[Any] = []

    if mode == "sync":
        def inner_reasoning(event):
            reasoning.append(event.text)

        def outer_reasoning(event):
            reasoning.append(event.text)
            visible.extend(
                adapter.stream_chat(
                    messages=[UserMessage("inner")],
                    buffer_chars=1,
                    capture_reasoning=True,
                    on_reasoning=inner_reasoning,
                    on_done=completed.append,
                )
            )

        visible.extend(
            adapter.stream_chat(
                messages=[UserMessage("outer")],
                buffer_chars=1,
                capture_reasoning=True,
                on_reasoning=outer_reasoning,
                on_done=completed.append,
            )
        )
    else:
        async def inner_reasoning(event):
            reasoning.append(event.text)

        async def outer_reasoning(event):
            reasoning.append(event.text)
            async for text in adapter.astream_chat(
                messages=[UserMessage("inner")],
                buffer_chars=1,
                capture_reasoning=True,
                on_reasoning=inner_reasoning,
                on_done=completed.append,
            ):
                visible.append(text)

        async def consume_outer():
            async for text in adapter.astream_chat(
                messages=[UserMessage("outer")],
                buffer_chars=1,
                capture_reasoning=True,
                on_reasoning=outer_reasoning,
                on_done=completed.append,
            ):
                visible.append(text)

        asyncio.run(consume_outer())

    assert reasoning == ["outer-reasoning", "inner-reasoning"]
    assert "".join(visible) == "inner-visibleouter-visible"
    assert len(completed) == 2
    assert len(observed_events) == 6
    assert len({id(event) for event, _ in observed_events}) == len(observed_events)
    states = {state_id for _, state_id in observed_events}
    assert sorted(
        sum(state_id == candidate for _, state_id in observed_events)
        for candidate in states
    ) == [3, 3]
    assert completed[0].response_id == "inner-response"
    assert completed[0].content == "inner-visible"
    assert [event.text for event in completed[0].reasoning_events] == ["inner-reasoning"]
    assert completed[1].response_id == "outer-response"
    assert completed[1].content == "outer-visible"
    assert [event.text for event in completed[1].reasoning_events] == ["outer-reasoning"]


@pytest.mark.unit
def test_native_reasoning_policy_keeps_builtin_dict_payload_boundary(
    monkeypatch, xai_runtime
):
    source = Source(
        [
            SSEEvent(
                event=None,
                data=UserDict(
                    {"type": "response.reasoning_text.delta", "delta": "private"}
                ),
            ),
            SSEEvent(event="response.completed", data={"response": native_response()}),
        ]
    )
    monkeypatch.setattr(XAIResponsesSyncClient, "stream", lambda self, **kwargs: source)
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    callbacks: list[Any] = []
    completed: list[Any] = []
    list(
        adapter.stream_chat(
            messages=[UserMessage("offline")],
            capture_reasoning=True,
            on_reasoning=callbacks.append,
            on_done=completed.append,
        )
    )
    assert callbacks == []
    assert completed[0].reasoning_events == []


@pytest.mark.unit
def test_native_async_close_closes_inherited_iterator_inside_running_loop(
    monkeypatch, xai_runtime
):
    source = AsyncSource(
        [
            SSEEvent(
                event="response.output_text.delta",
                data={"type": "response.output_text.delta", "delta": "x"},
            ),
            SSEEvent(event="response.completed", data={"response": native_response()}),
        ]
    )
    monkeypatch.setattr(XAIResponsesAsyncClient, "stream", lambda self, **kwargs: source)
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    completed: list[Any] = []

    async def consume_and_close():
        iterator = adapter.astream_chat(
            messages=[UserMessage("offline")],
            buffer_chars=1,
            on_done=completed.append,
        )
        assert await anext(iterator) == "x"
        await iterator.aclose()
        assert source.closed == 1
        assert completed == []

    asyncio.run(consume_and_close())


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("failure", ["schema", "pricing"])
def test_stream_cost_receipt_is_removed_after_finalization_failure(
    monkeypatch, xai_runtime, mode, failure
):
    response = {
        "object": "response",
        "model": "grok-4.7",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "not json"}],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 2, "cost_in_usd_ticks": 7},
    }
    terminal = SSEEvent(
        event="response.completed",
        data={"type": "response.completed", "response": response},
    )
    source = Source([terminal])
    async_source = AsyncSource([terminal])
    monkeypatch.setattr(XAIResponsesSyncClient, "stream", lambda self, **kwargs: source)
    monkeypatch.setattr(XAIResponsesAsyncClient, "stream", lambda self, **kwargs: async_source)
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    normalized: list[Any] = []
    finalize = adapter._finalize_stream_response

    def capture(candidate, **kwargs):
        normalized.append(candidate)
        return finalize(candidate, **kwargs)

    monkeypatch.setattr(adapter, "_finalize_stream_response", capture)
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    if failure == "pricing":
        schema = None
        monkeypatch.setattr(
            LLMAdapterBase,
            "_apply_response_pricing",
            lambda *_: (_ for _ in ()).throw(ValueError("native pricing failure")),
        )
    expected_error = JSONSchemaError if failure == "schema" else ValueError

    if mode == "sync":
        with pytest.raises(expected_error):
            list(
                adapter.stream_chat(
                    messages=[UserMessage("offline")],
                    json_schema=schema,
                )
            )
    else:
        async def consume():
            with pytest.raises(expected_error):
                async for _ in adapter.astream_chat(
                    messages=[UserMessage("offline")],
                    json_schema=schema,
                ):
                    pass

        asyncio.run(consume())

    assert len(normalized) == 1
    assert normalized[0].content == "not json"
    assert "_xai_reported_cost_receipt" not in normalized[0].__dict__


@pytest.mark.unit
def test_native_failed_event_is_mapped_by_validation_hook(monkeypatch, xai_runtime):
    event = SSEEvent(
        event="response.failed",
        data={"type": "response.failed", "error": {"type": "server_error", "message": "failed"}},
    )
    source = Source([event])
    monkeypatch.setattr(XAIResponsesSyncClient, "stream", lambda self, **kwargs: source)
    observed: list[Any] = []
    original = XAIAdapter._validate_responses_stream_event

    def validate(self, candidate):
        observed.append(candidate)
        return original(self, candidate)

    monkeypatch.setattr(XAIAdapter, "_validate_responses_stream_event", validate)
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    with pytest.raises(LLMAPIServerError):
        list(adapter.stream_chat(messages=[UserMessage("offline")]))
    assert len(observed) == 1
    assert source.closed == 1


@pytest.mark.unit
def test_native_payload_preparation_keeps_description_schema_reasoning_order(
    monkeypatch, xai_runtime
):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    valid_structured_response = native_response()
    valid_structured_response["output"][0]["content"][0]["text"] = '{"answer":"yes"}'
    adapter._client.create = lambda **_: valid_structured_response
    adapter._client.upload_file = lambda **_: "file-id"
    order: list[str] = []
    map_tools = adapter._map_tools
    validate_schema = adapter._validate_xai_structured_schema
    resolve_reasoning = adapter._resolve_reasoning_level
    prepare_slots = _documents._prepare_pdf_slots
    instructions = Messages([Prompt("system"), UserMessage("offline")]).to_openai_responses_instructions

    def map_tool_policy(tools):
        order.append("description")
        return map_tools(tools)

    def schema_policy(schema):
        order.append("schema")
        return validate_schema(schema)

    def reasoning_policy(level):
        order.append("reasoning")
        return resolve_reasoning(level)

    def document_policy(messages):
        order.append("documents")
        return prepare_slots(messages)

    monkeypatch.setattr(adapter, "_map_tools", map_tool_policy)
    monkeypatch.setattr(adapter, "_validate_xai_structured_schema", schema_policy)
    monkeypatch.setattr(adapter, "_resolve_reasoning_level", reasoning_policy)
    monkeypatch.setattr(_documents, "_prepare_pdf_slots", document_policy)
    monkeypatch.setattr(
        Messages,
        "to_openai_responses_instructions",
        lambda messages: (order.append("instructions"), instructions())[1],
    )
    normalized = Messages([Prompt("system"), UserMessage("offline")])
    adapter._build_responses_chat_params(
        normalized_messages=normalized,
        tools=[ToolSpec(name="lookup", description="lookup", json_schema={"type": "object"})],
        normalized_tool_choice=None,
        previous_response=None,
        effective_schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        capture_reasoning=False,
    )
    assert order.index("description") < order.index("schema")
    order.clear()
    adapter.chat(
        messages=[
            Prompt("system"),
            UserMessage(
                "read",
                files=[DocumentPart(data=b"pdf", media_type="application/pdf")],
            ),
        ],
        json_schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        reasoning_level="low",
    )
    assert order.index("schema") < order.index("reasoning")
    assert order.index("reasoning") < order.index("instructions")
    assert order.index("instructions") < order.index("documents")
    document_positions = [index for index, item in enumerate(order) if item == "documents"]
    assert len(document_positions) == 2
    assert all(index > order.index("instructions") for index in document_positions)


@pytest.mark.unit
def test_native_payload_preparation_maps_core_fields_and_schema_once(
    monkeypatch, xai_runtime
):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    tools = [ToolSpec(name="lookup", description="lookup", json_schema={"type": "object"})]
    mapping_choice = "lookup"
    tool_mapping_inputs: list[Any] = []
    choice_mapping_inputs: list[Any] = []
    schema_calls: list[tuple[dict, str]] = []
    core_schema_calls: list[tuple[dict, str]] = []

    original_tools = _ResponsesPayloadMixin._map_tools_to_openai_responses
    original_choice = _ResponsesPayloadMixin._map_tool_choice_to_openai_responses
    original_schema_validation = xai_adapter_module.validate_core_portable_schema
    original_core_schema_validation = core_adapter_module.validate_core_portable_schema

    def map_tools(self, candidate):
        tool_mapping_inputs.append(candidate)
        return original_tools(self, candidate)

    def map_choice(self, candidate):
        choice_mapping_inputs.append(candidate)
        return original_choice(self, candidate)

    def validate_schema(schema, *, provider):
        schema_calls.append((schema, provider))
        return original_schema_validation(schema, provider=provider)

    def validate_core_schema(schema, *, provider):
        core_schema_calls.append((schema, provider))
        return original_core_schema_validation(schema, provider=provider)

    monkeypatch.setattr(_ResponsesPayloadMixin, "_map_tools_to_openai_responses", map_tools)
    monkeypatch.setattr(
        _ResponsesPayloadMixin,
        "_map_tool_choice_to_openai_responses",
        map_choice,
    )
    monkeypatch.setattr(
        xai_adapter_module,
        "validate_core_portable_schema",
        validate_schema,
    )
    monkeypatch.setattr(
        core_adapter_module,
        "validate_core_portable_schema",
        validate_core_schema,
    )

    params = adapter._build_responses_chat_params(
        normalized_messages=Messages([UserMessage("offline")]),
        tools=tools,
        normalized_tool_choice=mapping_choice,
        previous_response=None,
        effective_schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        capture_reasoning=False,
    )

    assert tool_mapping_inputs.count(tools) == 1
    assert choice_mapping_inputs.count(mapping_choice) == 1
    assert len(schema_calls) == 1
    assert schema_calls[0][1] == "xai"
    assert core_schema_calls == []
    assert params["tools"] == original_tools(_ResponsesPayloadMixin(), tools)
    assert params["tool_choice"] == original_choice(
        _ResponsesPayloadMixin(),
        mapping_choice,
    )


@pytest.mark.parametrize("model", ["grok-4.7", "grok-4.6", "grok-4.5"])
def test_registered_httpx_client_uses_real_mocked_json_and_lazy_sse(
    monkeypatch, xai_runtime, model
):
    calls: list[httpx.Request] = []
    bodies = [
        httpx.Response(200, json=native_response(model)),
        httpx.Response(
            200,
            content=(
                'data: {"type":"response.output_text.delta","delta":"chunk"}\n\n'
                'data: [DONE]\n\n'
            ).encode(),
            headers={"content-type": "text/event-stream"},
        ),
        httpx.Response(200, json=native_response(model)),
        httpx.Response(
            200,
            content=(
                'data: {"type":"response.output_text.delta","delta":"chunk"}\n\n'
                'data: [DONE]\n\n'
            ).encode(),
            headers={"content-type": "text/event-stream"},
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return bodies.pop(0)

    original_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    reached: list[tuple[str, object]] = []
    for name in ("complete", "stream", "_send_request", "_stream_request"):
        original = getattr(OpenAICompatibleSyncClient, name)

        def wrapper(self, *args, _name=name, _original=original, **kwargs):
            reached.append((_name, self))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(OpenAICompatibleSyncClient, name, wrapper)

    facade = UniversalLLMAPIAdapter(
        organization="xai", model=model, api_key="offline-key", transport="httpx"
    )
    native_client = facade.adapter._client
    assert isinstance(native_client._sync_transport, HttpxSyncTransport)
    assert native_client.complete(model=model) == native_response(model)
    assert len(calls) == 1
    assert json.loads(calls[0].content) == {"model": model}

    stream = native_client.stream(model=model)
    assert len(calls) == 1  # HTTP opening remains lazy after source binding.
    assert next(stream).data["delta"] == "chunk"
    assert len(calls) == 2
    stream.close()
    assert len(calls) == 2

    assert facade.chat(messages=[{"role": "user", "content": "offline"}]).content == "done"
    assert len(calls) == 3
    visible = list(
        facade.stream_chat(messages=[{"role": "user", "content": "offline"}])
    )
    assert visible == ["chunk"]
    assert len(calls) == 4
    assert json.loads(calls[2].content)["model"] == model
    assert "store" not in json.loads(calls[2].content)
    assert calls[0].url == "https://api.x.ai/v1/responses"
    assert calls[1].url == "https://api.x.ai/v1/responses"
    assert calls[2].url == "https://api.x.ai/v1/responses"
    assert calls[3].url == "https://api.x.ai/v1/responses"
    raw_stream_payload = json.loads(calls[1].content)
    assert raw_stream_payload["stream"] is True
    assert raw_stream_payload["stream_options"] == {"include_usage": True}
    stream_payload = json.loads(calls[3].content)
    assert stream_payload["stream"] is True
    assert stream_payload["stream_options"] == {"include_usage": True}
    assert {name for name, _ in reached} == {
        "complete", "stream", "_send_request", "_stream_request"
    }
    assert all(isinstance(client, XAIResponsesSyncClient) for _, client in reached)


def test_xai_files_receipt_still_requires_builtin_dict(monkeypatch):
    class ReceiptTransport(Transport):
        def post_multipart(self, request, form, *, http_error_handler=None):
            return JSONResponse(UserDict({"id": "not-a-native-dict"}))

    client = make_client(monkeypatch, ReceiptTransport())
    with pytest.raises(LLMAPIClientError, match="without a file id"):
        client.upload_file(
            content=b"pdf",
            filename="document.pdf",
            content_type="application/pdf",
            expires_after=86_400,
        )


@pytest.mark.parametrize("model", ["grok-4.7", "grok-4.6", "grok-4.5"])
def test_registered_completed_paths_reach_shared_adapter_and_wire_helpers(
    monkeypatch, xai_runtime, model
):
    async_payloads: list[dict[str, Any]] = []
    sync_transport = Transport(response=native_response())
    monkeypatch.setattr(sync_module, "create_sync_transport", lambda name: sync_transport)

    async def async_request(url, *, headers, payload, timeout=None, http_error_handler=None):
        async_payloads.append(payload)
        return native_response()

    monkeypatch.setattr(async_module, "async_request", async_request)
    base_wire_builder = OpenAICompatibleAdapter._build_responses_wire_params
    wire_owners: list[object] = []

    def observe_wire_builder(self, **kwargs):
        wire_owners.append(self)
        return base_wire_builder(self, **kwargs)

    monkeypatch.setattr(
        OpenAICompatibleAdapter,
        "_build_responses_wire_params",
        observe_wire_builder,
    )
    facade = UniversalLLMAPIAdapter(
        organization="xai", model=model, api_key="offline-key"
    )
    adapter = facade.adapter
    assert type(adapter).__bases__ == (OpenAICompatibleAdapter,)
    assert XAIAdapter.chat is OpenAICompatibleAdapter.chat
    assert XAIAdapter.achat is OpenAICompatibleAdapter.achat

    sync_result = facade.chat(messages=[{"role": "user", "content": "offline"}])
    async_result = asyncio.run(
        facade.achat(messages=[{"role": "user", "content": "offline"}])
    )

    assert sync_result.content == "done"
    assert async_result.content == "done"
    assert len(sync_transport.requests) == 1
    assert len(async_payloads) == 1
    assert {id(owner) for owner in wire_owners} == {id(adapter)}
    assert sync_transport.requests[0].url == "https://api.x.ai/v1/responses"
    assert sync_transport.requests[0].payload["model"] == model
    assert async_payloads[0]["model"] == model
    assert all(not key.startswith("_xai_") for key in sync_transport.requests[0].payload)
    assert all(not key.startswith("_xai_") for key in async_payloads[0])
    assert "store" not in sync_transport.requests[0].payload
    assert "previous_response_id" not in sync_transport.requests[0].payload


@pytest.mark.parametrize("method_name", ["chat", "achat"])
def test_native_reasoning_validation_precedes_responses_serialization(
    xai_runtime, method_name
):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    messages = [Prompt("first"), Prompt("second"), UserMessage("user")]

    with pytest.raises(LLMReasoningLevelError):
        method = getattr(adapter, method_name)
        if method_name == "achat":
            asyncio.run(method(messages=messages, reasoning_level=True))
        else:
            method(messages=messages, reasoning_level=True)


@pytest.mark.parametrize("method_name", ["chat", "achat"])
def test_completed_pdf_upload_precedes_native_tool_history_serialization(
    xai_runtime, method_name
):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    uploads: list[bytes] = []
    adapter._client.upload_file = lambda *, content, **_: uploads.append(content) or "file-id"
    adapter._client.create = lambda **_: pytest.fail("generation ran after serialization failure")

    async def async_upload(*, content, **_):
        uploads.append(content)
        return "file-id"

    adapter._async_client.upload_file = async_upload
    adapter._async_client.create = lambda **_: pytest.fail(
        "generation ran after serialization failure"
    )
    document = DocumentPart(data=b"synthetic pdf", media_type="application/pdf")
    messages = [
        AIMessage("", [ToolCall("lookup", {"value": object()}, "call-1")]),
        UserMessage("read", files=[document]),
    ]

    with pytest.raises(TypeError):
        method = getattr(adapter, method_name)
        if method_name == "achat":
            asyncio.run(method(messages=messages))
        else:
            method(messages=messages)

    assert uploads == [b"synthetic pdf"]


def test_async_completed_binding_snapshots_upload_and_generation_state(
    monkeypatch, xai_runtime
):
    adapter = XAIAdapter(api_key="snapshot-key", model="grok-4.7")
    native_client = adapter._async_client
    bindings = []
    original_factory = adapter._create_async_client

    def capture_binding():
        binding = original_factory()
        bindings.append(binding)
        return binding

    monkeypatch.setattr(adapter, "_create_async_client", capture_binding)
    uploads: list[tuple[str, dict[str, str], Any]] = []
    requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    async def multipart_request(
        url, *, headers, form, timeout=None, http_error_handler=None
    ):
        uploads.append((url, dict(headers), form))
        native_client.api_key = "replacement-key"
        native_client.endpoint = "https://replacement.test/responses"
        native_client.create = lambda **_: pytest.fail("create was rebound")
        native_client.upload_file = lambda **_: pytest.fail("upload was rebound")
        return {"id": "snapshot-file"}

    async def async_request(
        url, *, headers, payload, timeout=None, http_error_handler=None
    ):
        requests.append((url, dict(headers), payload))
        return native_response()

    monkeypatch.setattr(async_module, "async_multipart_request", multipart_request)
    monkeypatch.setattr(async_module, "async_request", async_request)
    document = DocumentPart(data=b"synthetic pdf", media_type="application/pdf")
    response = asyncio.run(
        adapter.achat(
            messages=[UserMessage("read", files=[document])],
            timeout_s=9,
        )
    )

    assert response.content == "done"
    assert len(bindings) == len(uploads) == len(requests) == 1
    binding = bindings[0]
    assert binding.client is not native_client
    assert type(binding.client) is type(native_client)
    assert binding.client.api_key == "snapshot-key"
    assert binding.client.endpoint == "https://api.x.ai/v1/responses"
    assert binding.client._sync_transport is None
    assert binding.create.__self__ is binding.client
    assert binding.upload_file.__self__ is binding.client
    assert uploads[0][0] == "https://api.x.ai/v1/files"
    assert uploads[0][1]["Authorization"] == "Bearer snapshot-key"
    assert uploads[0][2].fields == (("expires_after", "86400"),)
    assert requests[0][0] == "https://api.x.ai/v1/responses"
    assert requests[0][1]["Authorization"] == "Bearer snapshot-key"
    assert requests[0][2]["input"][0]["content"][1] == {
        "type": "input_file",
        "file_id": "snapshot-file",
    }
    assert all(not key.startswith("_xai_") for key in requests[0][2])
    assert native_client.api_key == "replacement-key"
    assert native_client.endpoint == "https://replacement.test/responses"


@pytest.mark.parametrize("failure", ["schema", "pricing", "success"])
def test_completed_cost_receipt_is_consumed_without_retaining_provider_data(
    monkeypatch, xai_runtime, failure
):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    provider_response = native_response()
    provider_response["usage"]["cost_in_usd_ticks"] = 25_000_000
    if failure == "schema":
        provider_response["output"][0]["content"][0]["text"] = "not json"
    adapter._client.create = lambda **_: provider_response
    normalized_responses = []
    original_normalize = adapter._normalize_responses_response

    def capture_normalized(raw_response, *, capture_reasoning):
        result = original_normalize(
            raw_response,
            capture_reasoning=capture_reasoning,
        )
        normalized_responses.append(result)
        return result

    monkeypatch.setattr(adapter, "_normalize_responses_response", capture_normalized)
    if failure == "pricing":
        monkeypatch.setattr(
            LLMAdapterBase,
            "_apply_response_pricing",
            lambda *_: (_ for _ in ()).throw(ValueError("native pricing failure")),
        )
    invocation = lambda: adapter.chat(
        messages=[UserMessage("offline")],
        json_schema={
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        } if failure == "schema" else None,
    )

    if failure == "schema":
        with pytest.raises(JSONSchemaError):
            invocation()
    elif failure == "pricing":
        with pytest.raises(ValueError, match="native pricing failure"):
            invocation()
    else:
        response = invocation()
        assert response.cost_total == pytest.approx(0.0025)
        assert "_xai_reported_cost_receipt" not in response.__dict__
        assert all(value is not provider_response for value in response.__dict__.values())

    assert len(normalized_responses) == 1
    finalized_candidate = normalized_responses[0]
    assert "_xai_reported_cost_receipt" not in finalized_candidate.__dict__
    assert provider_response["usage"]["cost_in_usd_ticks"] == 25_000_000


@pytest.mark.parametrize("model", ["grok-4.7", "grok-4.6", "grok-4.5"])
def test_registered_httpx_facade_completed_path_reaches_shared_adapter(
    monkeypatch, xai_runtime, model
):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=native_response())

    original_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    facade = UniversalLLMAPIAdapter(
        organization="xai",
        model=model,
        api_key="offline-key",
        transport="httpx",
    )
    native_client = facade.adapter._client
    response = facade.chat(messages=[{"role": "user", "content": "offline"}])

    assert response.content == "done"
    assert isinstance(facade.adapter._client._sync_transport, HttpxSyncTransport)
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.x.ai/v1/responses"
    payload = json.loads(requests[0].content)
    assert payload["model"] == model
    assert all(not key.startswith("_xai_") for key in payload)
    assert native_client.endpoint == "https://api.x.ai/v1/responses"
