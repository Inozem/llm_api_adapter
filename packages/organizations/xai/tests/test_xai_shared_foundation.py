from __future__ import annotations

from collections import UserDict
import asyncio
from dataclasses import MISSING, dataclass, field, fields
import json
from pathlib import Path
import sys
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
import llm_api_adapter.universal_adapter as universal_module
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIServerError,
)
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
import llm_api_adapter_xai.clients.sync_client as sync_module
import llm_api_adapter_xai.clients.async_client as async_module
from llm_api_adapter_xai.clients.async_client import XAIResponsesAsyncClient
from llm_api_adapter_xai.clients.sync_client import XAIResponsesSyncClient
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
    return XAIResponsesSyncClient(api_key, "requests", endpoint)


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


def test_xai_async_client_initialization_never_constructs_sync_transport(monkeypatch):
    monkeypatch.setattr(
        sync_module,
        "create_sync_transport",
        lambda _: pytest.fail("async client constructed a sync transport"),
    )
    client = XAIResponsesAsyncClient("offline-key")
    assert client._sync_transport is None


def test_registered_async_facade_reaches_shared_engines_over_mocked_httpx(
    monkeypatch, xai_runtime
):
    calls: list[httpx.Request] = []
    responses = [
        httpx.Response(200, json=native_response()),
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
        model="grok-4.7",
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
    assert json.loads(calls[0].content)["model"] == "grok-4.7"
    assert json.loads(calls[1].content)["model"] == "grok-4.7"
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
    stream = client.stream(model="grok-test", stream=False)
    assert calls[0][0] == "https://proxy.test/prefix/responses"
    assert calls[0][1]["stream"] is True
    assert calls[0][1]["stream_options"] == {"include_usage": True}

    async def consume():
        assert (await anext(stream)).data["delta"] == "buffered"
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


def test_xai_async_stream_snapshots_url_handlers_and_helper_at_factory_time(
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
    formatter = lambda value: str(value).replace(
        "provider phrase", "safe snapshot detail"
    )
    client._set_diagnostic_formatter(formatter)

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
    assert factory_calls[0][0] == endpoint
    assert factory_calls[0][1]["Authorization"] == f"Bearer {key}"
    captured_handler = factory_calls[0][3]
    assert captured_handler.__self__ is not client
    assert captured_handler.__self__.api_key == key
    assert captured_handler.__self__._diagnostic_formatter is formatter
    assert core_urls == [endpoint]

    async def consume():
        assert (await anext(stream)).data["delta"] == "buffered"
        with pytest.raises(LLMAPIServerError) as failure:
            await anext(stream)
        assert "safe snapshot detail" in str(failure.value)
        assert key not in str(failure.value)
        assert replacement_key not in str(failure.value)

    asyncio.run(consume())
    assert source_closed == [1]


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
            SSEEvent(event="response.failed", data={"type": "response.failed", "code": "invalid_api_key", "message": "invalid API key"}),
            LLMAPIAuthorizationError,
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
    assert len(transport.requests) == 1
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
    monkeypatch, invoke_transport_callback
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

    if invoke_transport_callback:
        with pytest.raises(LLMAPIServerError) as failure:
            client.stream(model="grok-test")
    else:
        stream = client.stream(model="grok-test")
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
    if not invoke_transport_callback:
        assert source.closed == 1


def test_xai_sync_stream_close_before_consumption_closes_bound_source_once(monkeypatch):
    source = Source([SSEEvent(event=None, data={"data": "unused"})])
    transport = Transport(source=source)
    client = make_client(monkeypatch, transport)
    stream = client.stream(model="grok-test")
    stream.close()
    stream.close()
    assert source.closed == 1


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


def test_registered_native_client_reaches_inherited_sync_engines(monkeypatch, xai_runtime):
    source = Source(
        [
            SSEEvent(event="response.output_text.delta", data={"type": "response.output_text.delta", "delta": "done"}),
            SSEEvent(
                event="response.completed",
                data={"type": "response.completed", "response": native_response()},
            ),
        ]
    )
    transport = Transport(response=native_response(), source=source)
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
        organization="xai", model="grok-4.7", api_key="offline-key"
    )
    native = facade.adapter._client
    assert type(native).__bases__ == (OpenAICompatibleSyncClient,)
    assert facade.chat(messages=[{"role": "user", "content": "offline"}]).content == "done"
    assert list(facade.stream_chat(messages=[{"role": "user", "content": "offline"}])) == ["done"]

    reached = [(name, client) for name, client in calls]
    assert {name for name, client in reached if client is native} == {
        "complete", "stream", "_send_request"
    }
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
    assert transport.requests[0].payload["model"] == "grok-4.7"
    assert "store" not in transport.requests[0].payload
    assert transport.requests[1].payload["stream"] is True
    assert transport.requests[1].payload["stream_options"] == {"include_usage": True}
    assert source.closed == 1


def test_registered_httpx_client_uses_real_mocked_json_and_lazy_sse(monkeypatch, xai_runtime):
    calls: list[httpx.Request] = []
    bodies = [
        httpx.Response(200, json=native_response()),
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
    facade = UniversalLLMAPIAdapter(
        organization="xai",
        model="grok-4.7",
        api_key="offline-key",
        transport="httpx",
    )
    assert isinstance(facade.adapter._client._sync_transport, HttpxSyncTransport)
    assert facade.adapter._client.complete(model="grok-4.7")["object"] == "response"
    assert len(calls) == 1
    assert json.loads(calls[0].content) == {"model": "grok-4.7"}

    stream = facade.adapter._client.stream(model="grok-4.7")
    assert len(calls) == 1  # HTTP opening remains lazy after source binding.
    assert next(stream).data["delta"] == "chunk"
    assert len(calls) == 2
    stream.close()
    assert len(calls) == 2
    assert calls[0].url == "https://api.x.ai/v1/responses"
    assert calls[1].url == "https://api.x.ai/v1/responses"
    stream_payload = json.loads(calls[1].content)
    assert stream_payload["stream"] is True
    assert stream_payload["stream_options"] == {"include_usage": True}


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
