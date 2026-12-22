from __future__ import annotations

import json
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import requests_mock

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


URL = "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"
class Profile(NamedTuple):
    organization: str
    public_model: str
    hosted_model: str
    fixture: str | None


PROFILES = {
    "mistral": Profile("mistral", "mistral-small-2603", "mistralai/Mistral-Small-4-119B-2603", None),
    "kimi": Profile("kimi", "kimi-k2.6", "moonshotai/Kimi-K2.6", "infomaniak_kimi_profile"),
    "apertus": Profile("swiss-ai", "apertus-v1.5-70b", "swiss-ai/Apertus-v1.5-70B", "infomaniak_apertus_profile"),
    "glm": Profile("zai", "glm-5.3-flash", "zai-org/GLM-5.3-Flash", None),
}


def _activate_profile(request, profile):
    fixture = PROFILES[profile].fixture
    if fixture is not None:
        request.getfixturevalue(fixture)


def _sse_payload(events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


def _adapter(*, transport="requests", profile="mistral"):
    transport_kwargs = {} if transport == "requests" else {"transport": transport}
    return UniversalLLMAPIAdapter(
        organization=PROFILES[profile].organization, service_provider="infomaniak",
        model=PROFILES[profile].public_model,
        api_key="synthetic-key", **transport_kwargs,
    )


@pytest.fixture(params=list(PROFILES))
def reasoning_profile(request):
    _activate_profile(request, request.param)
    return request.param


@pytest.mark.unit
def test_verified_reasoning_controls_are_sent_and_unverified_efforts_are_omitted(reasoning_profile):
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json={"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
        _adapter(profile=reasoning_profile).chat([UserMessage("hello")], product_id=42, reasoning_level="high")
        high = mocker.last_request.json()
        _adapter(profile=reasoning_profile).chat([UserMessage("hello")], product_id=42, reasoning_level="none")
        none = mocker.last_request.json()
    assert high["reasoning_effort"] == "high"
    assert none["reasoning_effort"] == "none"
    assert high["model"] == PROFILES[reasoning_profile].hosted_model
    assert none["model"] == PROFILES[reasoning_profile].hosted_model


@pytest.mark.unit
def test_completed_high_reasoning_is_returned_only_when_requested(reasoning_profile):
    payload = {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "visible",
                "reasoning": " synthetic thought ",
            },
            "finish_reason": "stop",
        }]
    }
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=payload)
        without_capture = _adapter(profile=reasoning_profile).chat(
            [UserMessage("hello")], product_id=42, reasoning_level="high"
        )
        with_capture = _adapter(profile=reasoning_profile).chat(
            [UserMessage("hello")], product_id=42, reasoning_level="high", capture_reasoning=True
        )
        body = mocker.last_request.json()
    assert without_capture.reasoning_events == []
    assert without_capture.content == with_capture.content == "visible"
    assert [event.text for event in with_capture.reasoning_events] == [" synthetic thought "]
    assert body["reasoning_effort"] == "high"
    assert body["model"] == PROFILES[reasoning_profile].hosted_model


@pytest.mark.unit
@pytest.mark.parametrize("reasoning_level", ["none", "high"])
@pytest.mark.parametrize("profile", ["kimi", "apertus", "glm"])
def test_provider_omission_does_not_synthesize_reasoning(request, profile, reasoning_level):
    _activate_profile(request, profile)
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json={"choices": [{"message": {"role": "assistant", "content": "visible"}, "finish_reason": "stop"}]})
        response = _adapter(profile=profile).chat(
            [UserMessage("hello")], product_id=42, reasoning_level=reasoning_level,
            capture_reasoning=True,
        )
    assert response.content == "visible"
    assert response.reasoning_events == []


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
def test_sync_transport_sse_reasoning_is_opt_in_and_callback_errors_propagate(monkeypatch, transport, reasoning_profile):
    payload = _sse_payload([
        {"choices": [{"index": 0, "delta": {"reasoning": "first "}}]},
        {"choices": [{"index": 0, "delta": {"reasoning": "second"}}]},
        {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}},
    ])
    url = URL
    httpx_requests = []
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
            httpx_requests.append(json.loads(request.content))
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
    adapter = _adapter(transport=transport, profile=reasoning_profile)
    try:
        observed, done = [], []
        stream = adapter.stream_chat([UserMessage("hello")], product_id=42, reasoning_level="high", capture_reasoning=True,
                                     on_reasoning=observed.append, on_done=done.append)
        assert list(stream) == ["ok"]
        assert [item.text for item in observed] == ["first ", "second"]
        assert [item.text for item in done[0].reasoning_events] == ["first ", "second"]
        if transport == "requests":
            request_body = mocker.last_request.json()
        else:
            request_body = httpx_requests[0]
        assert request_body["model"] == PROFILES[reasoning_profile].hosted_model
        assert request_body["reasoning_effort"] == "high"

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
@pytest.mark.parametrize(
    ("provider_reasoning", "capture_reasoning", "reasoning_level"),
    [(True, False, "high"), (False, True, "high"), (False, True, "none")],
)
@pytest.mark.parametrize("profile", ["kimi", "apertus", "glm"])
def test_stream_reasoning_is_returned_only_when_provider_sends_it(
    request, profile, provider_reasoning, capture_reasoning, reasoning_level
):
    _activate_profile(request, profile)
    events = []
    if provider_reasoning:
        events.append({"choices": [{"index": 0, "delta": {"reasoning": "synthetic private fragment"}}]})
    events.append({"choices": [{"index": 0, "delta": {"content": "visible"}, "finish_reason": "stop"}]})
    payload = _sse_payload(events)
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, text=payload, headers={"Content-Type": "text/event-stream"})
        done, observed = [], []
        chunks = list(
            _adapter(profile=profile).stream_chat(
                [UserMessage("hello")],
                product_id=42,
                reasoning_level=reasoning_level,
                capture_reasoning=capture_reasoning,
                on_done=done.append,
                on_reasoning=observed.append,
            )
        )
    assert chunks == ["visible"]
    assert observed == []
    assert len(done) == 1
    assert done[0].content == "visible"
    assert done[0].reasoning_events == []


@pytest.mark.unit
@pytest.mark.parametrize("profile", ["kimi", "apertus", "glm"])
def test_reasoning_only_stream_returns_incomplete_response(request, profile):
    _activate_profile(request, profile)
    payload = _sse_payload([
        {"choices": [{"index": 0, "delta": {"reasoning": "synthetic reason A"}}]},
        {"choices": [{"index": 0, "delta": {"reasoning": "synthetic reason B"}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ])
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, text=payload, headers={"Content-Type": "text/event-stream"})
        done, observed = [], []
        with pytest.warns(UserWarning, match="returned empty content"):
            chunks = list(
                _adapter(profile=profile).stream_chat(
                    [UserMessage("hello")],
                    product_id=42,
                    max_tokens=2,
                    reasoning_level="high",
                    capture_reasoning=True,
                    on_done=done.append,
                    on_reasoning=observed.append,
                )
            )
    assert chunks == []
    assert len(done) == 1
    assert done[0].content is None
    assert done[0].incomplete_reason == "length"
    assert done[0].usage.total_tokens == 5
    assert mocker.last_request.json()["model"] == PROFILES[profile].hosted_model
    assert mocker.last_request.json()["max_completion_tokens"] == 2
    assert mocker.last_request.json()["reasoning_effort"] == "high"
    assert done[0].usage.output_tokens == 2
    assert [event.text for event in observed] == ["synthetic reason A", "synthetic reason B"]
    assert [event.text for event in done[0].reasoning_events] == ["synthetic reason A", "synthetic reason B"]


@pytest.mark.unit
def test_async_stream_reasoning_fragments_are_captured(monkeypatch, reasoning_profile):
    import asyncio
    from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter

    async def events():
        yield SimpleNamespace(data={"choices": [{"index": 0, "delta": {"reasoning": "why"}}]})
        yield SimpleNamespace(data={"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]})

    class Client:
        @staticmethod
        def _should_use_responses_api(model):
            return False

        async def _generate_stream(self, request):
            observed.append(request["kwargs"]["model"])
            async for event in events():
                yield event

    observed = []
    monkeypatch.setattr(InfomaniakAdapter, "_create_async_client", lambda self: Client())
    async def run():
        response = []
        adapter = _adapter(profile=reasoning_profile)
        stream = adapter.astream_chat([UserMessage("hello")], product_id=42, capture_reasoning=True, on_done=response.append)
        assert [text async for text in stream] == ["ok"]
        assert [event.text for event in response[0].reasoning_events] == ["why"]
        assert observed == [PROFILES[reasoning_profile].hosted_model]
    asyncio.run(run())
