"""Reported usage and CHF pricing through the public Infomaniak facade."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from llm_api_adapter.llm_registry.llm_registry import Pricing
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


def _adapter(transport="requests", *, organization="mistral", model="mistral-small-2603"):
    kwargs = {} if transport == "requests" else {"transport": transport}
    return UniversalLLMAPIAdapter(
        organization=organization,
        service_provider="infomaniak",
        model=model,
        api_key="synthetic-key",
        **kwargs,
    )


@pytest.fixture(params=["mistral", "kimi", "apertus", "glm"])
def pricing_profile(request):
    definitions = {
        "mistral": ("mistral", "mistral-small-2603", None,
                    .00002, .000015, "mistralai/Mistral-Small-4-119B-2603"),
        "kimi": ("kimi", "kimi-k2.6", "infomaniak_kimi_profile",
                 .00006, .00006, "moonshotai/Kimi-K2.6"),
        "apertus": ("swiss-ai", "apertus-v1.5-70b", "infomaniak_apertus_profile",
                    .00007, .00005, "swiss-ai/Apertus-v1.5-70B"),
        "glm": ("zai", "glm-5.3-flash", None,
                .00001, .000008, "zai-org/GLM-5.3-Flash"),
    }
    organization, model, fixture, input_cost, output_cost, wire_model = definitions[request.param]
    if fixture:
        request.getfixturevalue(fixture)
    return {
        "adapter": lambda transport="requests": _adapter(
            transport, organization=organization, model=model
        ),
        "input": input_cost,
        "output": output_cost,
        "wire_model": wire_model,
        "currency": "CHF",
    }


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


@pytest.mark.unit
def test_registered_kimi_uses_provider_rates_for_reported_usage(monkeypatch):
    _install_requests(monkeypatch, _reply(_usage(details={"cached_tokens": 0})))
    result = _adapter(organization="kimi", model="kimi-k2.6").chat(
        [UserMessage("hello")], product_id=12345
    )
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.cost_input == pytest.approx(0.00006)
    assert result.cost_output == pytest.approx(0.00006)
    assert result.cost_total == pytest.approx(0.00012)


@pytest.mark.unit
def test_registered_apertus_uses_provider_rates_for_reported_usage(monkeypatch):
    _install_requests(monkeypatch, _reply(_usage(details={"cached_tokens": 0})))
    result = _adapter(organization="swiss-ai", model="apertus-v1.5-70b").chat(
        [UserMessage("hello")], product_id=12345
    )
    assert result.cost_input == pytest.approx(0.00007)
    assert result.cost_output == pytest.approx(0.00005)
    assert result.cost_total == pytest.approx(0.00012)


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
@pytest.mark.parametrize("total, cached", [
    (110, 0), (120, 0), (120, 5),
], ids=["contradictory-total", "consistent-total", "unpriced-cache-read"])
def test_terminal_usage_only_sse_pricing_and_incompatible_total(
    monkeypatch, transport, total, cached, pricing_profile
):
    usage = _usage(total=total, details={"cached_tokens": cached})
    if transport == "requests":
        import requests
        def post(*args, **kwargs):
            assert kwargs["json"]["model"] == pricing_profile["wire_model"]
            return SimpleNamespace(
                iter_lines=lambda **kw: iter(_sse(usage).splitlines()),
                raise_for_status=lambda: None, close=lambda: None,
                headers={"Content-Type": "text/event-stream"},
            )
        monkeypatch.setattr(requests, "post", post)
    else:
        httpx = pytest.importorskip("httpx")
        from llm_api_adapter.llms import httpx_transport
        class ByteStream(httpx.SyncByteStream):
            def __iter__(self):
                yield _sse(usage).encode()
        def handler(req):
            assert json.loads(req.content)["model"] == pricing_profile["wire_model"]
            return httpx.Response(
                200, stream=ByteStream(),
                headers={"Content-Type": "text/event-stream"}, request=req,
            )
        client = httpx.Client(transport=httpx.MockTransport(
            handler
        ))
        monkeypatch.setattr(httpx_transport, "_require_httpx", lambda: SimpleNamespace(
            Client=lambda: client, TimeoutException=httpx.TimeoutException,
            HTTPStatusError=httpx.HTTPStatusError, RequestError=httpx.RequestError,
        ))
    done = []
    result = pricing_profile["adapter"](transport).stream_chat(
        [UserMessage("hello")], product_id=42, on_done=done.append
    )
    assert list(result) == ["ok"]
    assert len(done) == 1
    assert done[0].usage.total_tokens == (None if total == 110 else 120)
    assert done[0].usage.input_tokens == 100
    assert done[0].usage.output_tokens == 20
    assert done[0].usage.cached_tokens == cached
    assert done[0].cost_input == (
        None if cached else pytest.approx(pricing_profile["input"])
    )
    assert done[0].cost_output == pytest.approx(pricing_profile["output"])
    assert done[0].cost_total == (
        None if total == 110 or cached else pytest.approx(
            pricing_profile["input"] + pricing_profile["output"]
        )
    )
    assert done[0].currency == pricing_profile["currency"]


@pytest.mark.unit
def test_async_public_call_and_stream_usage_only_frame(monkeypatch, pricing_profile):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import async_streaming
    async def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == pricing_profile["wire_model"]
        if payload.get("stream"):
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
        adapter = pricing_profile["adapter"]()
        result = await adapter.achat([UserMessage("hello")], product_id=42)
        assert result.cost_total == pytest.approx(
            pricing_profile["input"] + pricing_profile["output"]
        )
        assert result.currency == pricing_profile["currency"]
        done = []
        stream = adapter.astream_chat([UserMessage("hello")], product_id=42, on_done=done.append)
        assert [part async for part in stream] == ["ok"]
        assert len(done) == 1
        assert done[0].usage.total_tokens is None
        assert done[0].usage.input_tokens == 100
        assert done[0].usage.output_tokens == 20
        assert done[0].cost_input == pytest.approx(pricing_profile["input"])
        assert done[0].cost_output == pytest.approx(pricing_profile["output"])
        assert done[0].cost_total is None
        assert done[0].currency == pricing_profile["currency"]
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
def test_caller_pricing_override_assignment_is_isolated(monkeypatch, pricing_profile):
    first, second = pricing_profile["adapter"](), pricing_profile["adapter"]()
    native = first.adapter
    native.pricing = Pricing.from_dict(
        [{"up_to_prompt_tokens": None, "input_per_1m": 1.0, "output_per_1m": 2.0}],
        currency="CHF",
    )
    _install_requests(monkeypatch, _reply(_usage(details={"cached_tokens": 0})))
    result = first.chat([UserMessage("hello")], product_id=42)
    assert result.cost_total == pytest.approx(.00014)
    assert result.currency == "CHF"
    assert second.adapter.pricing.tiers[0].in_per_token == pytest.approx(
        pricing_profile["input"] / 100
    )
    assert second.adapter.pricing.tiers[0].out_per_token == pytest.approx(
        pricing_profile["output"] / 20
    )
    _install_requests(monkeypatch, _reply(_usage(details={"cached_tokens": 0})))
    standard = second.chat([UserMessage("hello")], product_id=42)
    assert standard.cost_input == pytest.approx(pricing_profile["input"])
    assert standard.cost_output == pytest.approx(pricing_profile["output"])
    assert standard.cost_total == pytest.approx(
        pricing_profile["input"] + pricing_profile["output"]
    )
    assert standard.currency == "CHF"
    native.pricing.set_in_per_1m(3.0)
    updated = first.chat([UserMessage("hello")], product_id=42)
    assert updated.cost_total == pytest.approx(.00034)
    assert updated.currency == "CHF"


@pytest.mark.unit
@pytest.mark.parametrize("pricing_profile", ["kimi", "apertus", "glm"], indirect=True)
@pytest.mark.parametrize("details, expected_cached", [
    pytest.param({"cached_tokens": 0}, 0, id="explicit-zero"),
    pytest.param({"cached_tokens": 5}, 5, id="positive-unpriced"),
    pytest.param({}, None, id="missing"),
    pytest.param({"cached_tokens": -1}, None, id="invalid"),
])
def test_unpriced_cache_usage_and_chf_costs(
    monkeypatch, pricing_profile, details, expected_cached
):
    adapter = pricing_profile["adapter"]()
    tier = adapter.adapter.pricing.tiers[0]
    assert tier.cache_read_in_per_token is None
    assert tier.cache_write_in_per_token is None
    _install_requests(monkeypatch, _reply(_usage(details=details)))
    result = adapter.chat([UserMessage("hello")], product_id=42)
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.cached_tokens == expected_cached
    assert result.currency == "CHF"
    assert result.cost_output == pytest.approx(pricing_profile["output"])
    if expected_cached == 0:
        assert result.cost_input == pytest.approx(pricing_profile["input"])
        assert result.cost_total == pytest.approx(
            pricing_profile["input"] + pricing_profile["output"]
        )
    else:
        assert result.cost_input is None
        assert result.cost_total is None


@pytest.mark.unit
@pytest.mark.parametrize("pricing_profile", ["kimi", "apertus", "glm"], indirect=True)
def test_unpriced_cache_profiles_explicit_zero_usage_and_costs(monkeypatch, pricing_profile):
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    _install_requests(monkeypatch, _reply(usage))
    result = pricing_profile["adapter"]().chat(
        [UserMessage("hello")], product_id=42
    )
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0
    assert result.usage.total_tokens == 0
    assert result.usage.cached_tokens == 0
    assert result.cost_input == result.cost_output == result.cost_total == 0
    assert result.currency == "CHF"


@pytest.mark.unit
@pytest.mark.parametrize("pricing_profile", ["kimi", "apertus", "glm"], indirect=True)
@pytest.mark.parametrize("usage", [
    pytest.param(None, id="absent-usage"),
    pytest.param(_usage(total=..., details={"cached_tokens": 0}), id="absent-total"),
    pytest.param(_usage(total=110, details={"cached_tokens": 0}), id="contradictory-total"),
    pytest.param(
        {**_usage(details={"cached_tokens": 0}), "cache_creation_input_tokens": 9},
        id="unrecognized-cache-creation",
    ),
])
def test_unpriced_cache_profiles_sparse_usage_never_infers_cache_write_or_total(
    monkeypatch, pricing_profile, usage
):
    _install_requests(monkeypatch, _reply(usage))
    result = pricing_profile["adapter"]().chat(
        [UserMessage("hello")], product_id=42
    )
    if usage is None:
        assert result.usage is None
        assert result.cost_input is result.cost_output is result.cost_total is None
        return
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.currency == "CHF"
    assert result.usage.cache_write_tokens is None
    assert result.cost_output == pytest.approx(pricing_profile["output"])
    if usage.get("total_tokens") == 110:
        assert result.usage.total_tokens is None
        assert result.cost_input == pytest.approx(pricing_profile["input"])
        assert result.cost_total is None
    else:
        assert result.usage.total_tokens == usage.get("total_tokens")
        assert result.cost_input == pytest.approx(pricing_profile["input"])
        assert result.cost_total == pytest.approx(
            pricing_profile["input"] + pricing_profile["output"]
        )
