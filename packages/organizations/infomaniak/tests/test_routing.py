"""Deterministic product routing tests for Infomaniak."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import requests

from llm_api_adapter.errors import LLMConfigError
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


MODEL = "mistral-small-2603"
WIRE_MODEL = "mistralai/Mistral-Small-4-119B-2603"
PRODUCT_ROOT = "https://api.infomaniak.com/2/ai/{}/openai/v1"


@pytest.fixture(params=["kimi", "apertus", "glm"])
def profile_data(request):
    profiles = {
        "kimi": ("kimi", "kimi-k2.6", "moonshotai/Kimi-K2.6", "infomaniak_kimi_profile"),
        "apertus": ("swiss-ai", "apertus-v1.5-70b", "swiss-ai/Apertus-v1.5-70B", "infomaniak_apertus_profile"),
        "glm": ("zai", "glm-5.3-flash", "zai-org/GLM-5.3-Flash", None),
    }
    organization, model, wire_model, fixture_name = profiles[request.param]
    if fixture_name:
        request.getfixturevalue(fixture_name)
    return request.param, organization, model, wire_model


def _adapter(*, transport="requests"):
    kwargs = {}
    if transport != "requests":
        kwargs["transport"] = transport
    return UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model=MODEL,
        api_key="synthetic-infomaniak-key",
        **kwargs,
    )


def _reply():
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _requests_response():
    return SimpleNamespace(
        json=_reply,
        raise_for_status=lambda: None,
        close=lambda: None,
    )


def _assert_request(request, product_id):
    assert request.url == PRODUCT_ROOT.format(product_id) + "/chat/completions"
    assert request.headers["Authorization"] == "Bearer synthetic-infomaniak-key"
    assert request.headers["Content-Type"] == "application/json"
    assert request.content
    assert json.loads(request.content)["model"] == WIRE_MODEL


@pytest.mark.unit
def test_requests_sync_route_canonicalizes_product_and_preserves_wire_model(monkeypatch):
    observed = []

    def post(url, *, headers, json, timeout):
        observed.append((url, headers, json))
        return _requests_response()

    monkeypatch.setattr(requests, "post", post)
    _adapter().chat([UserMessage("hello")], product_id="00042")

    url, headers, payload = observed[0]
    assert url == PRODUCT_ROOT.format("42") + "/chat/completions"
    assert headers["Authorization"] == "Bearer synthetic-infomaniak-key"
    assert payload["model"] == WIRE_MODEL


@pytest.mark.unit
def test_sync_httpx_uses_mock_transport(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import httpx_transport

    observed = []

    def handler(request):
        observed.append(request)
        return httpx.Response(200, json=_reply(), request=request)

    real_client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        httpx_transport,
        "_require_httpx",
        lambda: SimpleNamespace(Client=lambda: real_client),
    )
    try:
        _adapter(transport="httpx").chat([UserMessage("hello")], product_id=42)
    finally:
        real_client.close()

    assert len(observed) == 1
    _assert_request(observed[0], "42")


@pytest.mark.unit
def test_async_achat_uses_httpx_mock_transport(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from llm_api_adapter.llms import async_streaming

    observed = []

    async def handler(request):
        observed.append(request)
        return httpx.Response(200, json=_reply(), request=request)

    monkeypatch.setattr(
        async_streaming,
        "_require_httpx",
        lambda: SimpleNamespace(
            AsyncClient=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            )
        ),
    )
    asyncio.run(_adapter().achat([UserMessage("hello")], product_id="00042"))

    assert len(observed) == 1
    _assert_request(observed[0], "42")


@pytest.mark.unit
@pytest.mark.parametrize(
    "product_id",
    [None, 0, -1, True, "", "0", "１２", "1.0", "42/path", " 42", "42 "],
)
def test_invalid_product_id_has_zero_sync_io(monkeypatch, product_id):
    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append((a, k)))
    with pytest.raises(LLMConfigError):
        _adapter().chat([UserMessage("hello")], product_id=product_id)
    assert calls == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "product_id",
    [None, 0, -1, True, "", "0", "１２", "1.0", "42/path", " 42", "42 "],
)
def test_invalid_product_id_has_zero_async_io(monkeypatch, product_id):
    from llm_api_adapter.llms import async_streaming

    calls = []

    def transport_attempted():
        calls.append(True)
        raise AssertionError("invalid product ID reached HTTPX")

    monkeypatch.setattr(async_streaming, "_require_httpx", transport_attempted)

    async def run():
        with pytest.raises(LLMConfigError):
            await _adapter().achat([UserMessage("hello")], product_id=product_id)

    asyncio.run(run())
    assert calls == []


@pytest.mark.unit
def test_overlapping_product_calls_keep_independent_routes(monkeypatch):
    barrier = Barrier(2, timeout=3)
    observed = []

    def post(url, *, headers, json, timeout):
        barrier.wait()
        observed.append((url, json["model"]))
        return _requests_response()

    monkeypatch.setattr(requests, "post", post)
    adapter = _adapter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(adapter.chat, [UserMessage("a")], product_id=101)
        second = pool.submit(adapter.chat, [UserMessage("b")], product_id="00202")
        first.result(timeout=5)
        second.result(timeout=5)

    assert sorted(observed) == sorted(
        [
            (PRODUCT_ROOT.format("101") + "/chat/completions", WIRE_MODEL),
            (PRODUCT_ROOT.format("202") + "/chat/completions", WIRE_MODEL),
        ]
    )


@pytest.mark.unit
def test_output_limit_allows_registry_cap_and_rejects_above_it(monkeypatch):
    calls = []

    def post(url, *, headers, json, timeout):
        calls.append(json)
        return _requests_response()

    monkeypatch.setattr(requests, "post", post)
    adapter = _adapter()
    limit = adapter.adapter.model_spec.limits.max_output_tokens
    adapter.chat([UserMessage("hello")], product_id=42, max_tokens=limit)
    assert calls[0]["max_completion_tokens"] == limit

    with pytest.raises(ValueError, match="output limit"):
        adapter.chat([UserMessage("hello")], product_id=42, max_tokens=limit + 1)
    assert len(calls) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "organization,model,wire_model,expected_limit",
    [
        ("kimi", "kimi-k2.6", "moonshotai/Kimi-K2.6", 256000),
        ("swiss-ai", "apertus-v1.5-70b", "swiss-ai/Apertus-v1.5-70B", 100000),
        ("zai", "glm-5.3-flash", "zai-org/GLM-5.3-Flash", 400000),
    ],
)
def test_registered_preview_output_limit_uses_registry_bound(
    monkeypatch, organization, model, wire_model, expected_limit
):
    calls = []

    def post(url, *, headers, json, timeout):
        calls.append(json)
        return _requests_response()

    monkeypatch.setattr(requests, "post", post)
    adapter = UniversalLLMAPIAdapter(
        organization=organization,
        service_provider="infomaniak",
        model=model,
        api_key="synthetic-infomaniak-key",
    )
    limit = adapter.adapter.model_spec.limits.max_output_tokens
    assert limit == expected_limit
    adapter.chat([UserMessage("hello")], product_id=42, max_tokens=limit)
    assert calls[0]["model"] == wire_model
    assert calls[0]["max_completion_tokens"] == limit
    with pytest.raises(ValueError, match="output limit"):
        adapter.chat([UserMessage("hello")], product_id=42, max_tokens=limit + 1)
    assert len(calls) == 1


@pytest.mark.unit
@pytest.mark.parametrize("max_tokens", ["256000", True])
def test_invalid_typed_max_tokens_raises_value_error(monkeypatch, max_tokens):
    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append((a, k)))
    with pytest.raises(ValueError, match="positive integer"):
        _adapter().chat([UserMessage("hello")], product_id=42, max_tokens=max_tokens)
    assert calls == []


@pytest.mark.unit
@pytest.mark.parametrize("product_id,canonical", [(42, "42"), ("00042", "42")])
@pytest.mark.parametrize("method", ["chat", "achat"])
def test_profile_route_uses_hosted_model_and_positive_ascii_product_id(
    monkeypatch, profile_data, product_id, canonical, method
):
    observed = []

    def post(url, *, headers, json, timeout):
        observed.append((url, headers, json))
        return _requests_response()

    monkeypatch.setattr(requests, "post", post)
    _, organization, model, wire_model = profile_data
    facade = UniversalLLMAPIAdapter(
        organization=organization, service_provider="infomaniak", model=model,
        api_key="synthetic-infomaniak-key",
    )
    if method == "chat":
        facade.chat([UserMessage("hello")], product_id=product_id)
    else:
        httpx = pytest.importorskip("httpx")
        from llm_api_adapter.llms import async_streaming

        async def handler(request):
            observed.append(
                (
                    str(request.url),
                    request.headers,
                    json.loads(request.content),
                )
            )
            return httpx.Response(200, json=_reply(), request=request)

        monkeypatch.setattr(
            async_streaming,
            "_require_httpx",
            lambda: SimpleNamespace(
                AsyncClient=lambda: httpx.AsyncClient(
                    transport=httpx.MockTransport(handler)
                )
            ),
        )
        asyncio.run(facade.achat([UserMessage("hello")], product_id=product_id))

    assert len(observed) == 1
    url, headers, payload = observed[0]
    assert url == PRODUCT_ROOT.format(canonical) + "/chat/completions"
    assert headers["Authorization"] == "Bearer synthetic-infomaniak-key"
    assert payload["model"] == wire_model
    assert facade.adapter.company == organization
    assert facade.adapter.service_provider == "infomaniak"
    assert facade.adapter.model == model


@pytest.mark.unit
@pytest.mark.parametrize(
    "product_kwargs",
    [
        pytest.param({}, id="omitted"),
        pytest.param({"product_id": None}, id="none"),
        pytest.param({"product_id": 0}, id="zero-int"),
        pytest.param({"product_id": -1}, id="negative-int"),
        pytest.param({"product_id": True}, id="bool"),
        pytest.param({"product_id": ""}, id="empty"),
        pytest.param({"product_id": "0"}, id="zero-string"),
        pytest.param({"product_id": "１２"}, id="non-ascii-digits"),
        pytest.param({"product_id": "1.0"}, id="decimal"),
        pytest.param({"product_id": "42/path"}, id="path"),
        pytest.param({"product_id": " 42"}, id="leading-space"),
        pytest.param({"product_id": "42 "}, id="trailing-space"),
    ],
)
@pytest.mark.parametrize("method", ["chat", "achat"])
def test_profile_invalid_product_id_is_rejected_before_transport(monkeypatch, profile_data, product_kwargs, method):
    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append((a, k)))
    _, organization, model, _ = profile_data
    facade = UniversalLLMAPIAdapter(
        organization=organization, service_provider="infomaniak", model=model,
        api_key="synthetic-infomaniak-key",
    )
    if method == "chat":
        with pytest.raises(LLMConfigError):
            facade.chat([UserMessage("hello")], **product_kwargs)
    else:
        from llm_api_adapter.llms import async_streaming

        def transport_attempted():
            calls.append(True)
            raise AssertionError("invalid product ID reached HTTPX")

        monkeypatch.setattr(async_streaming, "_require_httpx", transport_attempted)

        async def run():
            with pytest.raises(LLMConfigError):
                await facade.achat([UserMessage("hello")], **product_kwargs)

        asyncio.run(run())
    assert calls == []


@pytest.mark.unit
def test_overlapping_profile_calls_keep_product_routes_request_local(monkeypatch, profile_data):
    barrier = Barrier(2, timeout=3)
    observed = []

    def post(url, *, headers, json, timeout):
        barrier.wait()
        observed.append((url, json["model"], json["messages"][0]["content"]))
        return _requests_response()

    monkeypatch.setattr(requests, "post", post)
    _, organization, model, wire_model = profile_data
    facade = UniversalLLMAPIAdapter(
        organization=organization, service_provider="infomaniak", model=model,
        api_key="synthetic-infomaniak-key",
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(facade.chat, [UserMessage("a")], product_id=101)
        second = pool.submit(facade.chat, [UserMessage("b")], product_id="00202")
        first.result(timeout=5)
        second.result(timeout=5)

    assert sorted(observed) == sorted(
        [
            (PRODUCT_ROOT.format("101") + "/chat/completions", wire_model, "a"),
            (PRODUCT_ROOT.format("202") + "/chat/completions", wire_model, "b"),
        ]
    )
