"""Provider-local streaming and conversation continuity checks."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from llm_api_adapter.errors import LLMAPIClientError, LLMConfigError
from llm_api_adapter.models.messages.chat_message import AIMessage, UserMessage
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter
from llm_api_adapter_infomaniak.clients import InfomaniakSyncClient


PROFILE_DATA = {
    "glm": ("zai", "glm-5.3-flash", "zai-org/GLM-5.3-Flash"),
    "mistral": ("mistral", "mistral-small-2603", "mistralai/Mistral-Small-4-119B-2603"),
    "kimi": ("kimi", "kimi-k2.6", "moonshotai/Kimi-K2.6"),
    "apertus": ("swiss-ai", "apertus-v1.5-70b", "swiss-ai/Apertus-v1.5-70B"),
}


@pytest.fixture(params=list(PROFILE_DATA))
def profile(request):
    if request.param == "kimi":
        request.getfixturevalue("infomaniak_kimi_profile")
    elif request.param == "apertus":
        request.getfixturevalue("infomaniak_apertus_profile")
    return request.param


def _wire_model(profile):
    return PROFILE_DATA[profile][2]


def _adapter(*, transport="requests", profile="mistral"):
    transport_kwargs = {} if transport == "requests" else {"transport": transport}
    return UniversalLLMAPIAdapter(
        organization=PROFILE_DATA[profile][0],
        service_provider="infomaniak",
        model=PROFILE_DATA[profile][1],
        api_key="synthetic-infomaniak-key",
        **transport_kwargs,
    )


def _events(payloads):
    return [SimpleNamespace(data=payload) for payload in payloads]


def _payloads():
    return [
        {"id": "stream-1", "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]


def _sse(*payloads):
    return "".join(f"data: {json.dumps(payload)}\n\n" for payload in payloads).encode()


def _stream_payloads(model=None):
    return [
        {"id": "stream-1", **({"model": model} if model else {}), "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"reasoning_content": "hidden"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ]


def _previous_response():
    return ChatResponse.from_openai_response({
        "id": "prior-response-id",
        "choices": [{"message": {"role": "assistant", "content": "seed"}}],
    })


class _SyncClient:
    def __init__(self, observed):
        self.observed = observed

    @staticmethod
    def _should_use_responses_api(model):
        return False

    def _generate_stream(self, request):
        self.observed.append(request)
        return iter(_events(_payloads()))


class _AsyncClient:
    def __init__(self, observed):
        self.observed = observed

    @staticmethod
    def _should_use_responses_api(model):
        return False

    async def _generate_stream(self, request):
        self.observed.append(request)
        for event in _events(_payloads()):
            yield event


@pytest.mark.unit
def test_sync_stream_validates_before_return_and_routes_when_consumed(
    monkeypatch, profile
):
    observed = []
    monkeypatch.setattr(InfomaniakAdapter, "_create_sync_client", lambda self: _SyncClient(observed))
    adapter = _adapter(profile=profile)
    with pytest.raises(LLMConfigError):
        adapter.stream_chat([UserMessage("hello")])
    with pytest.raises(LLMConfigError):
        adapter.stream_chat([UserMessage("hello")], product_id=None)
    with pytest.raises(LLMConfigError):
        adapter.stream_chat([UserMessage("hello")], product_id="42/path")
    stream = adapter.stream_chat([UserMessage("hello")], product_id="00042")
    assert observed == []
    assert list(stream) == ["hello", " world"]
    provider_request = observed[0]
    assert provider_request["kwargs"]["model"] == _wire_model(profile)
    assert provider_request["kwargs"]["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.unit
def test_provider_requests_stream_uses_sse_and_normalizes_completion(
    monkeypatch, profile
):
    import requests

    observed = []

    class StreamResponse:
        def __init__(self):
            self.closed = False

        def raise_for_status(self):
            pass

        def iter_lines(self, **kwargs):
            return iter(_sse(*_stream_payloads(_wire_model(profile))).splitlines())

        def close(self):
            self.closed = True

    responses = []

    def post(url, *, headers, json, timeout, stream):
        observed.append((url, headers, json, stream))
        response = StreamResponse()
        responses.append(response)
        return response

    monkeypatch.setattr(requests, "post", post)
    done = []
    chunks = list(
        _adapter(profile=profile).stream_chat(
            [UserMessage("hello")], product_id="00073", on_done=done.append
        )
    )
    assert chunks == ["hello", " world"]
    assert len(done) == 1
    assert done[0].content == "hello world"
    assert done[0].usage.total_tokens == 5
    assert done[0].model == _wire_model(profile)
    url, headers, body, streaming = observed[0]
    assert url == "https://api.infomaniak.com/2/ai/73/openai/v1/chat/completions"
    assert headers["Authorization"] == "Bearer synthetic-infomaniak-key"
    assert body["model"] == _wire_model(profile)
    assert body["stream_options"] == {"include_usage": True}
    assert streaming is True
    assert responses[0].closed


@pytest.mark.unit
def test_sync_stream_callbacks_usage_and_early_close(monkeypatch, profile):
    observed = []
    done = []
    chunks = []
    monkeypatch.setattr(InfomaniakAdapter, "_create_sync_client", lambda self: _SyncClient(observed))
    stream = _adapter(profile=profile).stream_chat(
        [UserMessage("hello")], product_id=42, on_done=done.append, on_chunk=chunks.append
    )
    assert next(stream) == "hello"
    stream.close()
    assert done == []
    assert [chunk.text for chunk in chunks] == ["hello"]
    stream2 = _adapter(profile=profile).stream_chat([UserMessage("hello")], product_id=42, on_done=done.append)
    assert list(stream2) == ["hello", " world"]
    assert len(done) == 1
    assert done[0].content == "hello world"
    assert done[0].usage.input_tokens == 3
    assert done[0].usage.output_tokens == 2


@pytest.mark.unit
def test_stream_requests_ignore_previous_response_and_keep_full_history(
    monkeypatch, profile
):
    observed = []
    monkeypatch.setattr(InfomaniakAdapter, "_create_sync_client", lambda self: _SyncClient(observed))
    history = [UserMessage("first"), AIMessage("middle"), UserMessage("last")]
    first_response = _previous_response()
    list(_adapter(profile=profile).stream_chat(history, product_id=42))
    list(_adapter(profile=profile).stream_chat(history, product_id=42, previous_response=first_response))
    params = [request["kwargs"] for request in observed]
    assert params[0] == params[1]
    assert params[0]["messages"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "middle"},
        {"role": "user", "content": "last"},
    ]
    assert "previous_response_id" not in params[0]
    assert params[0]["model"] == _wire_model(profile)


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_completed_sync_chat_history_is_equivalent_with_previous_response(
    monkeypatch, profile, transport
):
    reply = {
        "id": "chat-1",
        "object": "chat.completion",
        "model": _wire_model(profile),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }
    payloads = []

    if transport == "requests":
        import requests

        def post(url, *, headers, json, timeout):
            payloads.append((url, headers["Authorization"], json))
            return SimpleNamespace(
                json=lambda: reply,
                raise_for_status=lambda: None,
                close=lambda: None,
            )

        monkeypatch.setattr(requests, "post", post)
        adapter_transport = "requests"
    else:
        httpx = pytest.importorskip("httpx")
        from llm_api_adapter.llms import httpx_transport
        clients = []

        def handler(request):
            payloads.append(
                (
                    str(request.url),
                    request.headers["authorization"],
                    json.loads(request.content),
                )
            )
            return httpx.Response(200, json=reply, request=request)

        def client_factory():
            client = httpx.Client(transport=httpx.MockTransport(handler))
            clients.append(client)
            return client

        monkeypatch.setattr(
            httpx_transport,
            "_require_httpx",
            lambda: SimpleNamespace(
                Client=client_factory,
                TimeoutException=httpx.TimeoutException,
                HTTPStatusError=httpx.HTTPStatusError,
                RequestError=httpx.RequestError,
            ),
        )
        adapter_transport = "httpx"

    try:
        history = [UserMessage("first"), AIMessage("middle"), UserMessage("last")]
        previous = _previous_response()
        responses = [
            _adapter(transport=adapter_transport, profile=profile).chat(history, product_id=42),
            _adapter(transport=adapter_transport, profile=profile).chat(
                history, product_id=42, previous_response=previous
            ),
        ]
    finally:
        if transport == "httpx":
            for client in clients:
                client.close()
    assert [response.content for response in responses] == ["ok", "ok"]
    assert [response.usage.total_tokens for response in responses] == [3, 3]
    assert [response.model for response in responses] == [_wire_model(profile)] * 2
    first_request, second_request = payloads
    first_url, first_auth, first_body = first_request
    second_url, second_auth, second_body = second_request
    assert first_url == second_url == (
        "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"
    )
    assert first_auth == second_auth == "Bearer synthetic-infomaniak-key"
    assert first_body == second_body
    assert first_body["messages"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "middle"},
        {"role": "user", "content": "last"},
    ]
    assert first_body["model"] == _wire_model(profile)
    assert "previous_response_id" not in first_body


@pytest.mark.unit
def test_completed_achat_history_is_equivalent_with_previous_response(
    monkeypatch, profile
):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import async_streaming

    payloads = []
    async def handler(request):
        payloads.append((str(request.url), request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(200, json={
            "id": "chat-1", "object": "chat.completion", "model": _wire_model(profile),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }, request=request)

    monkeypatch.setattr(
        async_streaming,
        "_require_httpx",
        lambda: SimpleNamespace(AsyncClient=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))),
    )
    history = [UserMessage("first"), AIMessage("middle"), UserMessage("last")]
    async def calls():
        previous = _previous_response()
        return [
            await _adapter(profile=profile).achat(history, product_id=42),
            await _adapter(profile=profile).achat(history, product_id=42, previous_response=previous),
        ]

    responses = asyncio.run(calls())
    assert [response.content for response in responses] == ["ok", "ok"]
    assert [response.usage.total_tokens for response in responses] == [3, 3]
    assert [response.model for response in responses] == [_wire_model(profile)] * 2
    first_request, second_request = payloads
    first_url, first_auth, first_body = first_request
    second_url, second_auth, second_body = second_request
    assert first_url == second_url == "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"
    assert first_auth == second_auth == "Bearer synthetic-infomaniak-key"
    assert first_body == second_body
    assert first_body["messages"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "middle"},
        {"role": "user", "content": "last"},
    ]
    assert first_body["model"] == _wire_model(profile)
    assert "previous_response_id" not in first_body


@pytest.mark.unit
def test_async_stream_validates_eagerly_then_routes_lazily_and_completes_once(
    monkeypatch, profile
):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import async_streaming

    observed = []
    done = []
    real_async_client = httpx.AsyncClient
    clients = []

    async def handler(request):
        observed.append(request)
        class SuccessStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield _sse(*_stream_payloads(_wire_model(profile)))
                yield b"data: [DONE]\n\n"

            async def aclose(self):
                pass

        return httpx.Response(
            200,
            stream=SuccessStream(),
            headers={"Content-Type": "text/event-stream"},
            request=request,
        )

    def async_client_factory():
        client = real_async_client(transport=httpx.MockTransport(handler))
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", async_client_factory)
    monkeypatch.setattr(async_streaming, "_require_httpx", lambda: httpx)
    adapter = _adapter(profile=profile)
    with pytest.raises(LLMConfigError):
        adapter.astream_chat([UserMessage("hello")])
    for invalid in (None, "42/path"):
        with pytest.raises(LLMConfigError):
            adapter.astream_chat([UserMessage("hello")], product_id=invalid)
    stream = adapter.astream_chat([UserMessage("hello")], product_id=73, on_done=done.append)
    assert observed == []

    async def consume():
        return [part async for part in stream]

    assert asyncio.run(consume()) == ["hello", " world"]
    assert len(observed) == 1
    provider_request = observed[0]
    assert str(provider_request.url) == "https://api.infomaniak.com/2/ai/73/openai/v1/chat/completions"
    assert provider_request.headers["Authorization"] == "Bearer synthetic-infomaniak-key"
    body = json.loads(provider_request.content)
    assert body["model"] == _wire_model(profile)
    assert body["stream_options"] == {"include_usage": True}
    assert len(done) == 1
    assert done[0].usage.total_tokens == 5
    assert done[0].content == "hello world"
    assert done[0].model == _wire_model(profile)
    assert clients[0].is_closed


@pytest.mark.unit
def test_async_stream_history_and_previous_response_are_equivalent(monkeypatch, profile):
    observed = []
    monkeypatch.setattr(InfomaniakAdapter, "_create_async_client", lambda self: _AsyncClient(observed))
    history = [UserMessage("first"), AIMessage("middle"), UserMessage("last")]

    async def consume(include_previous):
        kwargs = {"previous_response": _previous_response()} if include_previous else {}
        async for _ in _adapter(profile=profile).astream_chat(history, product_id=73, **kwargs):
            pass

    asyncio.run(consume(False))
    asyncio.run(consume(True))
    params = [request["kwargs"] for request in observed]
    assert params[0] == params[1]
    assert params[0]["messages"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "middle"},
        {"role": "user", "content": "last"},
    ]
    assert "previous_response_id" not in params[0]
    assert params[0]["model"] == _wire_model(profile)


@pytest.mark.unit
def test_async_stream_cancellation_closes_open_response_without_completion(
    monkeypatch, profile
):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import async_streaming

    started = None
    closed = []
    done = []
    real_async_client = httpx.AsyncClient
    clients = []

    async def run():
        nonlocal started
        started = asyncio.Event()
        gate = asyncio.Event()

        class BlockingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield _sse(_stream_payloads()[0])
                started.set()
                await gate.wait()

            async def aclose(self):
                closed.append(True)

        async def handler(request):
            return httpx.Response(
                200,
                stream=BlockingStream(),
                headers={"Content-Type": "text/event-stream"},
                request=request,
            )

        def client_factory():
            client = real_async_client(transport=httpx.MockTransport(handler))
            clients.append(client)
            return client

        monkeypatch.setattr(httpx, "AsyncClient", client_factory)
        monkeypatch.setattr(async_streaming, "_require_httpx", lambda: httpx)
        stream = _adapter(profile=profile).astream_chat([UserMessage("hello")], product_id=73, on_done=done.append)
        async def consume():
            async for _ in stream:
                pass
        task = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
        assert closed == [True]
        assert done == []
        assert clients[0].is_closed

    asyncio.run(run())


@pytest.mark.unit
def test_async_stream_failure_closes_response_without_completion(monkeypatch, profile):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import async_streaming

    closed = []
    done = []
    real_async_client = httpx.AsyncClient
    clients = []

    async def run():
        class FailingStream(httpx.AsyncByteStream):
            def __init__(self, request):
                self.request = request

            async def __aiter__(self):
                yield _sse(_stream_payloads()[0])
                raise httpx.ReadError("synthetic stream failure", request=self.request)

            async def aclose(self):
                closed.append(True)

        async def handler(request):
            return httpx.Response(
                200,
                stream=FailingStream(request),
                headers={"Content-Type": "text/event-stream"},
                request=request,
            )

        def client_factory():
            client = real_async_client(transport=httpx.MockTransport(handler))
            clients.append(client)
            return client

        monkeypatch.setattr(httpx, "AsyncClient", client_factory)
        monkeypatch.setattr(async_streaming, "_require_httpx", lambda: httpx)
        stream = _adapter(profile=profile).astream_chat([UserMessage("hello")], product_id=73, on_done=done.append)
        with pytest.raises(LLMAPIClientError, match="synthetic stream failure"):
            async for _ in stream:
                pass
    asyncio.run(run())
    assert closed == [True]
    assert done == []
    assert clients[0].is_closed


@pytest.mark.unit
def test_sync_httpx_stream_routes_product(monkeypatch, profile):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import httpx_transport

    observed = []
    payload = _sse(*_stream_payloads(_wire_model(profile))) + b"data: [DONE]\n\n"

    class ByteStream(httpx.SyncByteStream):
        def __iter__(self):
            yield payload

    def handler(request):
        observed.append(request)
        return httpx.Response(
            200, stream=ByteStream(), headers={"Content-Type": "text/event-stream"}, request=request
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        httpx_transport,
        "_require_httpx",
        lambda: SimpleNamespace(
            Client=lambda: client,
            TimeoutException=httpx.TimeoutException,
            HTTPStatusError=httpx.HTTPStatusError,
            RequestError=httpx.RequestError,
        ),
    )
    done = []
    try:
        assert list(_adapter(transport="httpx", profile=profile).stream_chat(
            [UserMessage("hello")], product_id=64, on_done=done.append
        )) == ["hello", " world"]
    finally:
        client.close()
    assert len(observed) == 1
    assert str(observed[0].url) == "https://api.infomaniak.com/2/ai/64/openai/v1/chat/completions"
    assert observed[0].headers["Authorization"] == "Bearer synthetic-infomaniak-key"
    request_body = json.loads(observed[0].content)
    assert request_body["model"] == _wire_model(profile)
    assert request_body["stream_options"] == {"include_usage": True}
    assert len(done) == 1
    assert done[0].usage.total_tokens == 5
    assert done[0].content == "hello world"
    assert done[0].model == _wire_model(profile)


@pytest.mark.unit
def test_sync_httpx_early_close_releases_response(monkeypatch, profile):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import httpx_transport

    closed = []

    class BlockingStream(httpx.SyncByteStream):
        def __iter__(self):
            yield _sse(_stream_payloads()[0])
            yield _sse(_stream_payloads()[1])

        def close(self):
            closed.append(True)

    def handler(request):
        return httpx.Response(
            200,
            stream=BlockingStream(),
            headers={"Content-Type": "text/event-stream"},
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        httpx_transport,
        "_require_httpx",
        lambda: SimpleNamespace(
            Client=lambda: client,
            TimeoutException=httpx.TimeoutException,
            HTTPStatusError=httpx.HTTPStatusError,
            RequestError=httpx.RequestError,
        ),
    )
    done = []
    stream = _adapter(transport="httpx", profile=profile).stream_chat(
        [UserMessage("hello")], product_id=64, on_done=done.append
    )
    assert next(stream) == "hello"
    stream.close()
    assert closed == [True]
    assert done == []
    client.close()


@pytest.mark.unit
def test_product_route_is_bound_per_stream_before_mixed_consumption(monkeypatch):
    observed = []

    def generate_stream(client, request):
        observed.append(client.endpoint)
        return iter(_events(_payloads()))

    monkeypatch.setattr(InfomaniakSyncClient, "_generate_stream", generate_stream)
    adapter = _adapter().adapter
    first = adapter.stream_chat([UserMessage("first")], product_id=81)
    second = adapter.stream_chat([UserMessage("second")], product_id=82)
    assert list(second) == ["hello", " world"]
    assert list(first) == ["hello", " world"]
    assert observed == [
        "https://api.infomaniak.com/2/ai/82/openai/v1",
        "https://api.infomaniak.com/2/ai/81/openai/v1",
    ]
