from unittest.mock import AsyncMock, patch

import pytest

from src.llm_api_adapter.llms.google.async_client import GeminiAsyncClient
from src.llm_api_adapter.llms.streaming import SSEEvent


@pytest.fixture
def client():
    return GeminiAsyncClient(api_key="test_api_key")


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
async def test_stream_binds_route_and_payload_before_iteration_but_headers_on_first_next(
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

        # stream() chooses the destination and applies model rules eagerly,
        # while request headers are created when async iteration starts.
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
        assert request.call_args.kwargs["headers"]["x-goog-api-key"] == "later-key"
        await events.aclose()

    assert closed == [True]
