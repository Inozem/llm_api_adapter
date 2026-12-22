"""Infomaniak keeps the compatible public error policy at its client boundary."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import requests
import requests_mock

from llm_api_adapter.errors import (
    LLMAPIClientError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPIUsageLimitError,
    LLMAPITokenLimitError,
)
from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter.models.messages.chat_message import UserMessage

KEY = "synthetic-infomaniak-secret"
PRODUCT = "12345"
PRODUCT_URL = f"https://api.infomaniak.com/2/ai/{PRODUCT}/openai/v1/chat/completions"
WIRE_MODEL = "mistralai/Mistral-Small-4-119B-2603"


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
    return organization, model, wire_model


@pytest.mark.unit
@pytest.mark.parametrize(
    "status,error_type",
    [
        (401, LLMAPIAuthorizationError),
        (403, LLMAPIAuthorizationError),
        (404, LLMAPIClientError),
        (429, LLMAPIRateLimitError),
        (500, LLMAPIServerError),
    ],
)
def test_mocked_requests_errors_keep_native_policy_and_do_not_fallback(status, error_type, caplog):
    facade = UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model="mistral-small-2603",
        api_key=KEY,
    )
    diagnostic = f"synthetic failure token={KEY} at {PRODUCT_URL}"
    body = {"error": {"type": "fixture_type", "code": "fixture_code", "message": diagnostic}}
    with requests_mock.Mocker() as mocker:
        request = mocker.post(requests_mock.ANY, status_code=status, json=body)
        with pytest.raises(error_type) as caught:
            facade.chat([UserMessage("hello")], max_tokens=8, product_id=PRODUCT)
        assert mocker.call_count == 1
    assert request.called
    assert request.last_request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.last_request.url == PRODUCT_URL
    assert json.loads(request.last_request.text)["model"] == WIRE_MODEL
    assert caught.value.provider_error.http_status == status
    assert caught.value.provider_error.code == "fixture_code"
    assert caught.value.provider_error.error_type == "fixture_type"
    assert "provider 'infomaniak'" in caplog.text
    assert "mistral-small-2603" in caplog.text
    assert KEY not in caplog.text
    assert f"/2/ai/{PRODUCT}/" not in caplog.text
    for rendered in (str(caught.value), caught.value.detail or "", caplog.text):
        assert KEY not in rendered
        assert PRODUCT_URL not in rendered
        assert "[REDACTED]" in rendered or "[redacted]" in rendered


@pytest.mark.unit
def test_caller_rule_precedes_provider_403_rule_on_real_request():
    facade = UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model="mistral-small-2603",
        api_key=KEY,
        error_rules=(ErrorRule(LLMAPIUsageLimitError, http_statuses=(403,)),),
    )
    with requests_mock.Mocker() as mocker:
        mocker.post(requests_mock.ANY, status_code=403, json={"error": {"message": "denied"}})
        with pytest.raises(LLMAPIUsageLimitError):
            facade.chat([UserMessage("hello")], product_id=PRODUCT)
        assert mocker.call_count == 1


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["httpx", "async_httpx"])
@pytest.mark.parametrize("status,error_type", [
    (401, LLMAPIAuthorizationError), (403, LLMAPIAuthorizationError),
    (404, LLMAPIClientError), (429, LLMAPIRateLimitError),
    (500, LLMAPIServerError),
])
def test_httpx_status_errors_match_requests_policy(transport, status, error_type, monkeypatch, caplog):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            status,
            json={"error": {"type": "forbidden", "code": "denied", "message": f"token={KEY} at {PRODUCT_URL}"}},
            request=request,
        )

    facade = UniversalLLMAPIAdapter(
        organization="mistral", service_provider="infomaniak", model="mistral-small-2603",
        api_key=KEY, transport="httpx",
    )
    if transport == "async_httpx":
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(httpx, "AsyncClient", lambda: client)
        with pytest.raises(error_type) as caught:
            asyncio.run(facade.achat([UserMessage("hello")], product_id=PRODUCT))
        asyncio.run(client.aclose())
    else:
        client = httpx.Client(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(httpx, "Client", lambda: client)
        with pytest.raises(error_type) as caught:
            facade.chat([UserMessage("hello")], product_id=PRODUCT)
        client.close()
    assert len(seen) == 1
    assert seen[0].url.host == "api.infomaniak.com"
    assert seen[0].url.path == f"/2/ai/{PRODUCT}/openai/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert caught.value.provider_error.http_status == status
    assert caught.value.provider_error.code == "denied"
    assert "provider 'infomaniak'" in caplog.text
    assert KEY not in caplog.text and f"/2/ai/{PRODUCT}/" not in caplog.text
    assert json.loads(seen[0].content)["model"] == WIRE_MODEL
    for rendered in (str(caught.value), caught.value.detail or "", caplog.text):
        assert KEY not in rendered
        assert PRODUCT_URL not in rendered
        assert "[REDACTED]" in rendered or "[redacted]" in rendered


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx", "async_httpx"])
def test_transport_timeout_maps_to_public_timeout(transport, monkeypatch):
    facade = UniversalLLMAPIAdapter(
        organization="mistral", service_provider="infomaniak", model="mistral-small-2603",
        api_key=KEY, transport="requests" if transport == "requests" else "httpx",
    )
    if transport == "requests":
        with requests_mock.Mocker() as mocker:
            mocker.post(requests_mock.ANY, exc=requests.Timeout("synthetic timeout"))
            with pytest.raises(LLMAPITimeoutError):
                facade.chat([UserMessage("hello")], product_id=PRODUCT)
            assert mocker.call_count == 1
    elif transport == "httpx":
        def handler(request):
            raise httpx.ReadTimeout("synthetic timeout", request=request)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(httpx, "Client", lambda: client)
        try:
            with pytest.raises(LLMAPITimeoutError):
                facade.chat([UserMessage("hello")], product_id=PRODUCT)
        finally:
            client.close()
    else:
        def handler(request):
            raise httpx.ReadTimeout("synthetic async timeout", request=request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(httpx, "AsyncClient", lambda: client)
        async def invoke():
            with pytest.raises(LLMAPITimeoutError):
                await facade.achat([UserMessage("hello")], product_id=PRODUCT)

        try:
            asyncio.run(invoke())
        finally:
            asyncio.run(client.aclose())


@pytest.mark.unit
@pytest.mark.parametrize(
    "code,error_type",
    [
        ("fixture_usage_limit", LLMAPIUsageLimitError),
        ("fixture_token_limit", LLMAPITokenLimitError),
    ],
)
def test_caller_declared_limit_codes_keep_public_error_categories(code, error_type):
    facade = UniversalLLMAPIAdapter(
        organization="mistral", service_provider="infomaniak", model="mistral-small-2603",
        api_key=KEY,
        error_rules=(ErrorRule(error_type, codes=(code,)),),
    )
    with requests_mock.Mocker() as mocker:
        mocker.post(
            requests_mock.ANY, status_code=400,
            json={"error": {"code": code, "message": "synthetic limit"}},
        )
        with pytest.raises(error_type) as caught:
            facade.chat([UserMessage("hello")], product_id=PRODUCT)
        assert mocker.call_count == 1
    assert caught.value.provider_error.code == code


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx", "async_httpx"])
@pytest.mark.parametrize(
    "provider_error_type,error_type,caller_override",
    [
        ("UsageLimitError", LLMAPIUsageLimitError, False),
        ("TokenLimitError", LLMAPITokenLimitError, False),
        ("UsageLimitError", LLMAPITokenLimitError, True),
    ],
)
def test_sse_failure_and_caller_code_override_all_transports(
    transport, provider_error_type, error_type, caller_override, monkeypatch, caplog
):
    code = "fixture_sse_code"
    failure_type = error_type
    error_rules = (ErrorRule(LLMAPITokenLimitError, codes=(code,)),) if caller_override else ()
    facade = UniversalLLMAPIAdapter(
        organization="mistral", service_provider="infomaniak", model="mistral-small-2603",
        api_key=KEY,
        transport="requests" if transport == "requests" else "httpx",
        error_rules=error_rules,
    )
    error_event = {"type": provider_error_type, "error": {
        "type": provider_error_type, "code": code,
        "message": f"synthetic stream failure token={KEY} at {PRODUCT_URL}",
    }}
    body = f"event: error\ndata: {json.dumps(error_event)}\n\n"
    seen = []
    on_done = []
    if transport == "requests":
        with requests_mock.Mocker() as mocker:
            mocker.post(requests_mock.ANY, status_code=200, text=body)
            with pytest.raises(failure_type) as caught:
                list(facade.stream_chat([UserMessage("hello")], product_id=PRODUCT, on_done=on_done.append))
            assert mocker.call_count == 1
            seen.append(mocker.last_request)
            caught_error = caught.value
    else:
        def handler(request):
            seen.append(request)
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"}, request=request)

        if transport == "httpx":
            client = httpx.Client(transport=httpx.MockTransport(handler))
            monkeypatch.setattr(httpx, "Client", lambda: client)
            try:
                with pytest.raises(failure_type) as caught:
                    list(facade.stream_chat([UserMessage("hello")], product_id=PRODUCT, on_done=on_done.append))
                caught_error = caught.value
            finally:
                client.close()
        else:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            monkeypatch.setattr(httpx, "AsyncClient", lambda: client)

            async def consume():
                with pytest.raises(failure_type) as caught:
                    async for _ in facade.astream_chat(
                        [UserMessage("hello")], product_id=PRODUCT, on_done=on_done.append
                    ):
                        pass
                return caught.value

            try:
                caught_error = asyncio.run(consume())
            finally:
                asyncio.run(client.aclose())
    assert not on_done
    assert caught_error.provider_error.http_status is None
    assert caught_error.provider_error.code == code
    assert caught_error.provider_error.error_type == provider_error_type
    assert len(seen) == 1
    if transport == "requests":
        assert seen[0].url == PRODUCT_URL
        request_body = json.loads(seen[0].text)
    else:
        assert str(seen[0].url) == PRODUCT_URL
        request_body = json.loads(seen[0].content)
    assert request_body["model"] == WIRE_MODEL
    for rendered in (str(caught_error), caught_error.detail or "", caplog.text):
        assert KEY not in rendered
        assert PRODUCT_URL not in rendered
        assert "[REDACTED]" in rendered or "[redacted]" in rendered


@pytest.mark.unit
@pytest.mark.parametrize("status", [401, 403])
def test_authorization_errors_redact_key_and_product_id(
    profile_data, status, caplog
):
    product_url = f"https://api.infomaniak.com/2/ai/{PRODUCT}/openai/v1/chat/completions"
    organization, model, wire_model = profile_data
    facade = UniversalLLMAPIAdapter(
        organization=organization, service_provider="infomaniak", model=model,
        api_key=KEY,
    )
    body = {
        "error": {
            "type": "fixture_type",
            "code": "fixture_code",
            "message": f"synthetic failure token={KEY} at {product_url}",
        }
    }
    with requests_mock.Mocker() as mocker:
        request = mocker.post(requests_mock.ANY, status_code=status, json=body)
        with pytest.raises(LLMAPIAuthorizationError) as caught:
            facade.chat([UserMessage("hello")], product_id=PRODUCT)
        assert mocker.call_count == 1

    assert request.last_request.url == product_url
    assert json.loads(request.last_request.text)["model"] == wire_model
    assert facade.adapter.company == organization
    assert facade.adapter.service_provider == "infomaniak"
    assert facade.adapter.model == model
    assert caught.value.provider_error.http_status == status
    assert caught.value.provider_error.code == "fixture_code"
    assert "provider 'infomaniak'" in caplog.text
    assert model in caplog.text
    assert KEY not in caplog.text
    assert f"/2/ai/{PRODUCT}/" not in caplog.text
    for rendered in (str(caught.value), caught.value.detail or "", caplog.text):
        assert KEY not in rendered
        assert product_url not in rendered
        assert f"/2/ai/{PRODUCT}/" not in rendered
