from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import requests_mock

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


URL = "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"


def _adapter(*, transport="requests"):
    transport_kwargs = {} if transport == "requests" else {"transport": transport}
    return UniversalLLMAPIAdapter(
        organization="mistral", service_provider="infomaniak",
        model="mistral-small-2603", api_key="synthetic-key", **transport_kwargs,
    )


@pytest.mark.unit
def test_verified_reasoning_controls_are_sent_and_unverified_efforts_are_omitted():
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json={"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
        _adapter().chat([UserMessage("hello")], product_id=42, reasoning_level="high")
        high = mocker.last_request.json()
        _adapter().chat([UserMessage("hello")], product_id=42, reasoning_level="none")
        none = mocker.last_request.json()
    assert high["reasoning_effort"] == "high"
    assert none["reasoning_effort"] == "none"


@pytest.mark.unit
def test_completed_reasoning_is_returned_only_when_requested():
    payload = {"choices": [{"message": {"role": "assistant", "content": "ok", "reasoning": " checked "}, "finish_reason": "stop"}]}
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=payload)
        without_capture = _adapter().chat([UserMessage("hello")], product_id=42)
        with_capture = _adapter().chat([UserMessage("hello")], product_id=42, capture_reasoning=True)
    assert without_capture.reasoning_events == []
    assert [event.text for event in with_capture.reasoning_events] == [" checked "]


@pytest.mark.unit
def test_unknown_model_warns_and_omits_reasoning_effort():
    adapter = UniversalLLMAPIAdapter(
        organization="mistral", service_provider="infomaniak",
        model="unregistered-test-model", api_key="synthetic-key",
    )
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json={"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
        with pytest.warns(UserWarning, match="reasoning is disabled"):
            adapter.chat([UserMessage("hello")], product_id=42, reasoning_level="high")
        body = mocker.last_request.json()
    assert "reasoning_effort" not in body


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_sync_transport_sse_reasoning_is_opt_in_and_callback_errors_propagate(monkeypatch, transport):
    payload = "".join("data: " + json.dumps(event) + "\n\n" for event in [
        {"choices": [{"index": 0, "delta": {"reasoning": "first "}}]},
        {"choices": [{"index": 0, "delta": {"reasoning": "second"}}]},
        {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}},
    ]) + "data: [DONE]\n\n"
    url = URL
    if transport == "requests":
        mocker = requests_mock.Mocker()
        mocker.post(url, text=payload, headers={"Content-Type": "text/event-stream"})
        mocker.start()
    else:
        import httpx
        from llm_api_adapter.llms import httpx_transport
        class ByteStream(httpx.SyncByteStream):
            def __iter__(self):
                yield payload.encode()
        def handler(request):
            return httpx.Response(200, stream=ByteStream(), headers={"Content-Type": "text/event-stream"}, request=request)
        clients = []
        def client_factory():
            client = httpx.Client(transport=httpx.MockTransport(handler))
            clients.append(client)
            return client
        monkeypatch.setattr(httpx_transport, "_require_httpx", lambda: SimpleNamespace(
            Client=client_factory, TimeoutException=httpx.TimeoutException,
            HTTPStatusError=httpx.HTTPStatusError, RequestError=httpx.RequestError,
        ))
    adapter = _adapter(transport=transport)
    try:
        observed, done = [], []
        stream = adapter.stream_chat([UserMessage("hello")], product_id=42, capture_reasoning=True,
                                     on_reasoning=observed.append, on_done=done.append)
        assert list(stream) == ["ok"]
        assert [item.text for item in observed] == ["first ", "second"]
        assert [item.text for item in done[0].reasoning_events] == ["first ", "second"]

        def fail(_event):
            raise RuntimeError("caller callback")
        broken = adapter.stream_chat([UserMessage("hello")], product_id=42, capture_reasoning=True, on_reasoning=fail)
        with pytest.raises(RuntimeError, match="caller callback"):
            list(broken)
    finally:
        if transport == "requests":
            mocker.stop()
        else:
            for client in clients:
                client.close()


@pytest.mark.unit
def test_async_stream_reasoning_fragments_are_captured(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter

    async def events():
        yield SimpleNamespace(data={"choices": [{"index": 0, "delta": {"reasoning": "why"}}]})
        yield SimpleNamespace(data={"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]})

    class Client:
        @staticmethod
        def _should_use_responses_api(model):
            return False

        async def _generate_stream(self, request):
            async for event in events():
                yield event

    monkeypatch.setattr(InfomaniakAdapter, "_create_async_client", lambda self: Client())
    async def run():
        response = []
        adapter = _adapter()
        stream = adapter.astream_chat([UserMessage("hello")], product_id=42, capture_reasoning=True, on_done=response.append)
        assert [text async for text in stream] == ["ok"]
        assert [event.text for event in response[0].reasoning_events] == ["why"]
    asyncio.run(run())
