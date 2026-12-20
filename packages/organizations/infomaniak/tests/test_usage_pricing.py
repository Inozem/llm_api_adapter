"""Reported usage and CHF pricing through the public Infomaniak facade."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from llm_api_adapter.llm_registry.llm_registry import Pricing
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


def _adapter(transport="requests"):
    kwargs = {} if transport == "requests" else {"transport": transport}
    return UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model="mistral-small-2603",
        api_key="synthetic-key",
        **kwargs,
    )


def _usage(total=120, details=...):
    data = {"prompt_tokens": 100, "completion_tokens": 20}
    if total is not ...:
        data["total_tokens"] = total
    if details is not ...:
        data["prompt_tokens_details"] = details
    return data


def _reply(usage):
    return {
        "choices": [{
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }],
        "usage": usage,
    }


def _sse(usage):
    frames = [
        {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": usage},
    ]
    return "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"


def _install_requests(monkeypatch, body):
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: SimpleNamespace(
        json=lambda: body,
        raise_for_status=lambda: None,
        close=lambda: None,
    ))


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_completed_public_calls_price_reported_components(monkeypatch, transport):
    if transport == "requests":
        _install_requests(
            monkeypatch,
            _reply(_usage(total=..., details={"cached_tokens": 0})),
        )
    else:
        httpx = pytest.importorskip("httpx")
        from llm_api_adapter.llms import httpx_transport
        body = _reply(_usage(total=..., details={"cached_tokens": 0}))
        client = httpx.Client(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=body, request=req)
        ))
        monkeypatch.setattr(httpx_transport, "_require_httpx", lambda: SimpleNamespace(
            Client=lambda: client, TimeoutException=httpx.TimeoutException,
            HTTPStatusError=httpx.HTTPStatusError, RequestError=httpx.RequestError,
        ))
    result = _adapter(transport).chat([UserMessage("hello")], product_id=42)
    assert result.usage.total_tokens is None
    assert result.cost_input == pytest.approx(.00002)
    assert result.cost_output == pytest.approx(.000015)
    assert result.cost_total == pytest.approx(.000035)


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_terminal_usage_only_sse_pricing_and_incompatible_total(monkeypatch, transport):
    if transport == "requests":
        import requests
        monkeypatch.setattr(requests, "post", lambda *a, **k: SimpleNamespace(
            iter_lines=lambda **kw: iter(
                _sse(_usage(total=110, details={"cached_tokens": 0})).splitlines()
            ),
            raise_for_status=lambda: None, close=lambda: None,
            headers={"Content-Type": "text/event-stream"},
        ))
    else:
        httpx = pytest.importorskip("httpx")
        from llm_api_adapter.llms import httpx_transport
        class ByteStream(httpx.SyncByteStream):
            def __iter__(self):
                yield _sse(
                    _usage(total=110, details={"cached_tokens": 0})
                ).encode()
        client = httpx.Client(transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                stream=ByteStream(),
                headers={"Content-Type": "text/event-stream"},
                request=req,
            )
        ))
        monkeypatch.setattr(httpx_transport, "_require_httpx", lambda: SimpleNamespace(
            Client=lambda: client, TimeoutException=httpx.TimeoutException,
            HTTPStatusError=httpx.HTTPStatusError, RequestError=httpx.RequestError,
        ))
    done = []
    result = _adapter(transport).stream_chat(
        [UserMessage("hello")], product_id=42, on_done=done.append
    )
    assert list(result) == ["ok"]
    assert len(done) == 1
    assert done[0].usage.total_tokens is None
    assert done[0].usage.input_tokens == 100
    assert done[0].usage.output_tokens == 20
    assert done[0].cost_input == pytest.approx(.00002)
    assert done[0].cost_output == pytest.approx(.000015)
    assert done[0].cost_total is None


@pytest.mark.unit
def test_async_public_call_and_stream_usage_only_frame(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import async_streaming
    async def handler(request):
        if json.loads(request.content).get("stream"):
            stream = _sse(
                _usage(total=110, details={"cached_tokens": 0})
            ).encode()
            return httpx.Response(
                200,
                content=stream,
                headers={"Content-Type": "text/event-stream"},
                request=request,
            )
        body = _reply(_usage(total=..., details={"cached_tokens": 0}))
        return httpx.Response(200, json=body, request=request)
    monkeypatch.setattr(async_streaming, "_require_httpx", lambda: SimpleNamespace(
        AsyncClient=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        TimeoutException=httpx.TimeoutException, HTTPStatusError=httpx.HTTPStatusError,
        RequestError=httpx.RequestError,
    ))
    async def run():
        adapter = _adapter()
        result = await adapter.achat([UserMessage("hello")], product_id=42)
        assert result.cost_total == pytest.approx(.000035)
        done = []
        stream = adapter.astream_chat([UserMessage("hello")], product_id=42, on_done=done.append)
        assert [part async for part in stream] == ["ok"]
        assert len(done) == 1
        assert done[0].usage.total_tokens is None
        assert done[0].usage.input_tokens == 100
        assert done[0].usage.output_tokens == 20
        assert done[0].cost_total is None
    asyncio.run(run())


@pytest.mark.unit
def test_missing_cache_read_blocks_input_and_total_but_explicit_zero_prices(monkeypatch):
    # The public profile's observed cache reads make absent cache evidence unknown.
    adapter = _adapter()
    from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter
    native = adapter.adapter
    assert isinstance(native, InfomaniakAdapter)
    _install_requests(monkeypatch, _reply(_usage(details=...)))
    priced = adapter.chat([UserMessage("hello")], product_id=42)
    assert priced.cost_input is None
    assert priced.cost_output == pytest.approx(.000015)
    assert priced.cost_total is None
    _install_requests(monkeypatch, _reply(_usage(details={"cached_tokens": 0})))
    priced = adapter.chat([UserMessage("hello")], product_id=42)
    assert priced.cost_input == pytest.approx(.00002)


@pytest.mark.unit
@pytest.mark.parametrize("usage", [
    pytest.param(
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
         "prompt_tokens_details": {"cached_tokens": 0}}, id="explicit-zero",
    ),
    pytest.param(
        {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
         "prompt_tokens_details": {"cached_tokens": -1}}, id="invalid-cache-counter",
    ),
    pytest.param(
        {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
         "prompt_tokens_details": {"cached_tokens": 5}}, id="unpriceable-cache-read",
    ),
    pytest.param(
        {"prompt_tokens": -1, "completion_tokens": True, "total_tokens": "120",
         "prompt_tokens_details": {"cached_tokens": 0}}, id="invalid-token-counters",
    ),
])
def test_public_chat_zero_invalid_and_unpriceable_accounting(monkeypatch, usage):
    _install_requests(monkeypatch, _reply(usage))
    result = _adapter().chat([UserMessage("hello")], product_id=42)
    if usage["prompt_tokens"] == 0:
        assert result.usage.input_tokens == 0
        assert result.usage.output_tokens == 0
        assert result.usage.total_tokens == 0
        assert result.cost_total == 0
    else:
        if usage["prompt_tokens"] == -1:
            assert result.usage.input_tokens is None
            assert result.usage.output_tokens is None
            assert result.usage.total_tokens is None
        else:
            assert result.usage.input_tokens == 100
            assert result.usage.output_tokens == 20
            assert result.usage.total_tokens == 120
        assert result.cost_input is None
        expected_output = (
            None if usage["completion_tokens"] is True else pytest.approx(.000015)
        )
        assert result.cost_output == expected_output
        assert result.cost_total is None


@pytest.mark.unit
def test_public_chat_with_absent_usage_keeps_costs_unknown(monkeypatch):
    _install_requests(monkeypatch, _reply(None))
    result = _adapter().chat([UserMessage("hello")], product_id=42)
    assert result.usage is None
    assert result.cost_input is None
    assert result.cost_output is None
    assert result.cost_total is None


@pytest.mark.unit
def test_caller_pricing_override_assignment_is_isolated(monkeypatch):
    first, second = _adapter(), _adapter()
    native = first.adapter
    native.pricing = Pricing.from_dict(
        [{"up_to_prompt_tokens": None, "input_per_1m": 1.0, "output_per_1m": 2.0}],
        currency="CHF",
    )
    _install_requests(monkeypatch, _reply(_usage(details={"cached_tokens": 0})))
    result = first.chat([UserMessage("hello")], product_id=42)
    assert result.cost_total == pytest.approx(.00014)
    assert second.adapter.pricing.tiers[0].in_per_token == pytest.approx(.2 / 1_000_000)
    _install_requests(monkeypatch, _reply(_usage(details={"cached_tokens": 0})))
    standard = second.chat([UserMessage("hello")], product_id=42)
    assert standard.cost_total == pytest.approx(.000035)
    native.pricing.set_in_per_1m(3.0)
    updated = first.chat([UserMessage("hello")], product_id=42)
    assert updated.cost_total == pytest.approx(.00034)
