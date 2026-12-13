from dataclasses import asdict
from unittest.mock import AsyncMock, patch

import pytest

from src.llm_api_adapter.llms.google.async_client import GeminiAsyncClient
from src.llm_api_adapter.llms.streaming import SSEEvent
from src.llm_api_adapter.errors.llm_api_error import LLMAPITimeoutError


@pytest.fixture
def client():
    return GeminiAsyncClient(api_key="test_api_key")


@pytest.mark.unit
def test_async_client_keeps_transport_field_without_creating_sync_transport():
    with patch(
        "src.llm_api_adapter.llms.google.sync_client.create_sync_transport"
    ) as create_sync_transport:
        client = GeminiAsyncClient(api_key="test_api_key")

    create_sync_transport.assert_not_called()
    assert client.transport == "requests"
    assert client._sync_transport is None
    assert asdict(client)["_sync_transport"] is None


@pytest.mark.unit
def test_async_client_preserves_sync_transport_validation():
    with pytest.raises(ValueError, match="transport must be either 'requests' or 'httpx'"):
        GeminiAsyncClient(api_key="test_api_key", transport="unsupported")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_chat_completion_uses_async_transport_and_payload_normalization(client):
    request = AsyncMock(return_value={"candidates": [{"content": "Hello"}]})

    with patch(
        "src.llm_api_adapter.llms.google.async_client.async_request",
        request,
    ):
        result = await client.chat_completion(
            "gemini-3.8-flash",
            contents=[],
            generationConfig={"thinkingConfig": {"thinkingLevel": "low"}},
        )

    assert result == {"candidates": [{"content": "Hello"}]}
    request.assert_awaited_once()
    assert request.await_args.args[0].endswith(
        "/models/gemini-3.8-flash:generateContent"
    )
    assert request.await_args.kwargs["headers"] == {
        "x-goog-api-key": "test_api_key",
        "Content-Type": "application/json",
    }
    assert request.await_args.kwargs["payload"] == {
        "model": "gemini-3.8-flash",
        "contents": [],
        "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}},
    }


@pytest.mark.asyncio
@pytest.mark.unit
async def test_stream_closes_event_iterator_when_consumer_stops(client):
    closed = []

    async def source():
        try:
            yield SSEEvent(
                event=None,
                data={"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]},
            )
        finally:
            closed.append(True)

    with patch(
        "src.llm_api_adapter.llms.google.async_client.async_stream_request",
        return_value=source(),
    ) as request:
        events = client.stream("gemini-3.8-flash", contents=[])
        assert await events.__anext__() == SSEEvent(
            event=None,
            data={"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]},
        )
        await events.aclose()

    assert request.call_args.args[0].endswith(
        "/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
    )
    assert request.call_args.kwargs["payload"] == {
        "model": "gemini-3.8-flash",
        "contents": [],
    }
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_stream_binds_route_payload_and_headers_before_iteration(
    client,
):
    event = SSEEvent(
        event=None,
        data={"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]},
    )
    closed = []

    async def source():
        try:
            yield event
        finally:
            closed.append(True)

    client.endpoint = "https://initial.example/v1beta"
    with patch(
        "src.llm_api_adapter.llms.google.async_client.async_stream_request",
        return_value=source(),
    ) as request:
        with patch.object(
            client,
            "_prepare_chat_payload_for_model",
            wraps=client._prepare_chat_payload_for_model,
        ) as prepare_payload:
            events = client.stream("gemini-3.8-flash", contents=[])
            prepare_payload.assert_called_once_with(
                "gemini-3.8-flash", {"contents": []}
            )

        # stream() chooses the destination, applies model rules and binds
        # headers eagerly, while async iteration dispatches on first read.
        request.assert_not_called()
        client.endpoint = "https://later.example/v1beta"
        client.api_key = "later-key"

        assert await events.__anext__() == event
        assert request.call_args.args[0] == (
            "https://initial.example/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
        )
        assert request.call_args.kwargs["payload"] == {
            "model": "gemini-3.8-flash",
            "contents": [],
        }
        assert request.call_args.kwargs["headers"]["x-goog-api-key"] == "test_api_key"
        await events.aclose()

    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_inherited_async_stream_handler_maps_deadline_and_uses_prepared_key(
    client,
):
    closed = []

    async def source():
        try:
            yield SSEEvent(
                event=None,
                data={
                    "error": {
                        "code": "original-secret-key",
                        "status": "DEADLINE_EXCEEDED",
                        "message": "synthetic deadline",
                    }
                },
            )
        finally:
            closed.append(True)

    client.api_key = "original-secret-key"
    with patch(
        "src.llm_api_adapter.llms.google.async_client.async_stream_request",
        return_value=source(),
    ):
        events = client.stream("gemini-3.8-flash", contents=[])
        client.api_key = "rotated-secret-key"
        with pytest.raises(LLMAPITimeoutError, match="synthetic deadline") as caught:
            await events.__anext__()

    assert caught.value.provider_error.http_status is None
    assert caught.value.provider_error.code is None
    assert caught.value.provider_error.error_type == "DEADLINE_EXCEEDED"
    assert "original-secret-key" not in repr(caught.value.provider_error)
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_async_native_failed_event_keeps_one_argument_handler_override(client):
    calls = []
    event = SSEEvent(
        event=None,
        data={"error": {"status": "DEADLINE_EXCEEDED", "message": "deadline"}},
    )

    async def source():
        yield event

    client._handle_stream_error = lambda received: calls.append(received)
    with patch(
        "src.llm_api_adapter.llms.google.async_client.async_stream_request",
        return_value=source(),
    ):
        events = client.stream("gemini-3.8-flash", contents=[])
        assert [item async for item in events] == [event]

    assert calls == [event]
