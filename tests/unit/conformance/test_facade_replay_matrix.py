"""Successful, mocked HTTP replay for every installed facade route and mode."""

from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import urlsplit

import httpx
import pytest
import requests_mock
import respx

from tests.fixtures.anthropic_compatible import (
    events_to_sse_lines as messages_events_to_sse_lines,
    messages_event_trace,
    text_response as messages_text_response,
)
from tests.fixtures.openai_compatible import (
    responses_text_response,
    responses_text_sse_lines,
    text_response as chat_text_response,
    text_sse_lines,
)
from tests.unit.conformance.test_facade_contract import (
    _COMPATIBLE_EXECUTION_LANES,
    _events_as_sse_body,
    _google_response,
    _google_stream_events,
)
from tests.unit.conformance.test_provider_error_parity import _ROUTES, _facade


_LANES = _COMPATIBLE_EXECUTION_LANES


def _body(route):
    if route.name == "gemini":
        response = _google_response("ok")
        response["modelVersion"] = route.model
        events = _google_stream_events()
        return response, _events_as_sse_body(events)
    if route.path.endswith("/messages"):
        response = messages_text_response(
            "ok", model=route.model, usage={"input_tokens": 2, "output_tokens": 3}
        )
        events = messages_event_trace(
            [{"type": "text", "text": "Hello!"}],
            model=route.model,
            usage_start={"input_tokens": 2, "output_tokens": 0},
            usage_delta={"output_tokens": 3},
        )
        return response, "\r\n".join(messages_events_to_sse_lines(events)) + "\r\n"
    if route.path.endswith("/responses"):
        response = responses_text_response("ok", model=route.model)
        return response, "\r\n".join(responses_text_sse_lines("Hello!", model=route.model)) + "\r\n"
    response = chat_text_response("ok", model=route.model)
    return response, "\r\n".join(text_sse_lines("Hello!", fragments=("He", "llo!"))) + "\r\n"


def _invoke(facade, route, lane, callbacks):
    method, _transport = lane
    kwargs = {
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 64,
        **(route.call_kwargs or {}),
    }
    if method in ("stream_chat", "astream_chat"):
        kwargs.update(buffer_chars=64, on_chunk=callbacks[0], on_done=callbacks[1])
    if method == "chat":
        return facade.chat(**kwargs)
    if method == "achat":
        return asyncio.run(facade.achat(**kwargs))
    if method == "stream_chat":
        visible = list(facade.stream_chat(**kwargs))
        return visible

    async def consume():
        visible = [part async for part in facade.astream_chat(**kwargs)]
        return visible

    return asyncio.run(consume())


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("lane", _LANES, ids=lambda lane: f"{lane[0]}-{lane[1]}")
def test_facade_successful_http_replay_matrix(route, lane):
    method, transport = lane
    is_stream = method in ("stream_chat", "astream_chat")
    facade = _facade(route, transport)
    expected_response, stream_body = _body(route)
    chunks = []
    completed = []
    callback_order = []

    def on_chunk(chunk):
        chunks.append(chunk)
        callback_order.append("chunk")

    def on_done(response):
        completed.append(response)
        callback_order.append("done")

    callbacks = (on_chunk, on_done)
    url_suffix = route.path
    if route.name == "gemini":
        operation = (
            "streamGenerateContent"
            if method in ("stream_chat", "astream_chat")
            else "generateContent"
        )
        url_suffix = f"/models/{route.model}:{operation}"
    if route.name == "qwen":
        url_suffix = "/apps/anthropic/v1/messages"

    if transport == "requests":
        with requests_mock.Mocker(real_http=False) as mocker:
            if is_stream:
                mocker.post(
                    requests_mock.ANY,
                    text=stream_body,
                    headers={"Content-Type": "text/event-stream"},
                )
            else:
                mocker.post(requests_mock.ANY, json=expected_response)
            result = _invoke(facade, route, lane, callbacks)
            assert mocker.call_count == 1
            request = mocker.last_request
            request_url = request.url
            payload = request.json()
    else:
        with respx.mock(assert_all_called=True) as router:
            mocked = router.post(re.compile(r"https?://.*")).mock(
                return_value=(
                    httpx.Response(
                        200,
                        text=stream_body,
                        headers={"Content-Type": "text/event-stream"},
                    )
                    if method in ("stream_chat", "astream_chat")
                    else httpx.Response(200, json=expected_response)
                )
            )
            result = _invoke(facade, route, lane, callbacks)
            assert mocked.call_count == 1
            request = mocked.calls[0].request
            request_url = str(request.url)
            payload = json.loads(request.content)

    if method in ("stream_chat", "astream_chat"):
        visible = result
        assert len(completed) == 1
        result = completed[0]
        assert "".join(visible) == "Hello!"
        assert result.content == "Hello!"
        assert callback_order == ["chunk", "done"]
    else:
        assert result.content == "ok"
    assert request.method == "POST"
    parsed_url = urlsplit(request_url)
    assert parsed_url.path.endswith(url_suffix)
    if route.name == "gemini" and method in ("stream_chat", "astream_chat"):
        assert parsed_url.query == "alt=sse"
    expected_model = (
        getattr(facade.adapter.model_spec, "provider_model", None) or route.model
    )
    assert payload["model"] == expected_model
    if route.name == "gemini":
        assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
        assert payload["generationConfig"]["maxOutputTokens"] == 64
        assert "stream" not in payload
    elif route.path.endswith("/messages"):
        assert payload["messages"] == [{"role": "user", "content": "Hello"}]
        assert payload["max_tokens"] == 64
    elif route.path.endswith("/responses"):
        assert payload["input"] == [{"role": "user", "content": "Hello"}]
        assert payload["max_output_tokens"] == 64
    else:
        assert payload["messages"] == [{"role": "user", "content": "Hello"}]
        token_field = "max_completion_tokens" if route.organization in {"openai", "openai_compatible"} else "max_tokens"
        assert payload[token_field] == 64
    if route.name != "gemini":
        if is_stream:
            assert payload["stream"] is True
        else:
            assert "stream" not in payload
    if method in ("stream_chat", "astream_chat"):
        assert chunks[-1].text == "Hello!"
