"""Infomaniak structured output wire and terminal behavior."""

from __future__ import annotations

import asyncio
import json

import pytest
import requests_mock

from llm_api_adapter.errors import JSONSchemaError
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from tests.fixtures.openai_compatible import chat_completion_response, portable_schema
from tests.fixtures.structured_output import (
    INLINE_NESTED_OBJECT_SCHEMA,
    NestedPydanticResponse,
)

URL = "https://api.infomaniak.com/2/ai/12345/openai/v1/chat/completions"


def _adapter():
    return UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model="mistral-small-2603",
        api_key="synthetic-key",
    )


def _kimi_adapter():
    return UniversalLLMAPIAdapter(
        organization="kimi", service_provider="infomaniak", model="kimi-k2.6",
        api_key="synthetic-key",
    )


def _apertus_adapter():
    return UniversalLLMAPIAdapter(
        organization="swiss-ai", service_provider="infomaniak",
        model="apertus-v1.5-70b", api_key="synthetic-key",
    )


def _glm_adapter():
    return UniversalLLMAPIAdapter(
        organization="zai", service_provider="infomaniak",
        model="glm-5.3-flash", api_key="synthetic-key",
    )


_STRUCTURED_PROFILES = {
    "mistral": (None, _adapter, "mistralai/Mistral-Small-4-119B-2603"),
    "kimi": ("infomaniak_kimi_profile", _kimi_adapter, "moonshotai/Kimi-K2.6"),
    "apertus": ("infomaniak_apertus_profile", _apertus_adapter, "swiss-ai/Apertus-v1.5-70B"),
    "glm": (None, _glm_adapter, "zai-org/GLM-5.3-Flash"),
}


@pytest.fixture(params=tuple(_STRUCTURED_PROFILES), ids=tuple(_STRUCTURED_PROFILES))
def infomaniak_profile(request):
    fixture_name, adapter_factory, wire_model = _STRUCTURED_PROFILES[request.param]
    if fixture_name:
        request.getfixturevalue(fixture_name)
    return adapter_factory(), wire_model


def _structured_response(content, *, finish_reason="stop", message_fields=None):
    message = {"role": "assistant", "content": content}
    message.update(message_fields or {})
    return chat_completion_response(message=message, finish_reason=finish_reason)


@pytest.mark.unit
def test_explicit_schema_and_typed_response_send_strict_nested_schema_and_parse(
    infomaniak_profile
):
    adapter, expected_model = infomaniak_profile
    content = '{"contact":{"name":"Ada"}}'
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=_structured_response(content))
        response = adapter.chat(
            [UserMessage("json")],
            product_id=12345,
            json_schema=INLINE_NESTED_OBJECT_SCHEMA,
        )
        explicit_body = json.loads(mocker.last_request.text)
        typed_response = adapter.chat(
            [UserMessage("json")],
            product_id=12345,
            response_model=NestedPydanticResponse,
        )
        typed_body = json.loads(mocker.last_request.text)
        assert mocker.call_count == 2

    expected_schema = {
        "type": "object",
        "properties": {
            "contact": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            }
        },
        "required": ["contact"],
        "additionalProperties": False,
    }
    explicit_format = explicit_body["response_format"]
    assert explicit_format["type"] == "json_schema"
    assert explicit_format["json_schema"]["strict"] is True
    assert explicit_format["json_schema"]["schema"] == expected_schema
    typed_format = typed_body["response_format"]
    typed_schema = typed_format["json_schema"]["schema"]
    assert typed_format["type"] == "json_schema"
    assert typed_format["json_schema"]["strict"] is True
    assert typed_schema["type"] == "object"
    assert typed_schema["properties"]["contact"]["type"] == "object"
    assert typed_schema["properties"]["contact"]["properties"]["name"]["type"] == "string"
    assert typed_schema["properties"]["contact"]["required"] == ["name"]
    assert response.parsed_json == {"contact": {"name": "Ada"}}
    assert isinstance(typed_response.parsed_model, NestedPydanticResponse)
    assert typed_response.parsed_model.model_dump() == {"contact": {"name": "Ada"}}
    assert typed_response.parsed_json == {"contact": {"name": "Ada"}}
    assert explicit_body["model"] == typed_body["model"] == expected_model


@pytest.mark.unit
@pytest.mark.parametrize(
    ("content", "use_response_model"),
    [("not json", False), ('{"contact":{"name":42}}', True)],
)
def test_malformed_syntax_and_pydantic_invalid_value_raise_public_error(
    infomaniak_profile, content, use_response_model
):
    adapter, expected_model = infomaniak_profile
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=_structured_response(content))
        with pytest.raises(JSONSchemaError):
            kwargs = (
                {"response_model": NestedPydanticResponse}
                if use_response_model
                else {"json_schema": INLINE_NESTED_OBJECT_SCHEMA}
            )
            adapter.chat([UserMessage("json")], product_id=12345, **kwargs)
        assert mocker.call_count == 1
        assert json.loads(mocker.last_request.text)["model"] == expected_model


@pytest.mark.unit
@pytest.mark.parametrize(
    ("finish_reason", "message_fields", "expected"),
    [
        ("stop", {"content": None, "refusal": "refused"}, "refusal"),
        ("length", {"content": '{"contact":{"name":"Ada"}}'}, "incomplete"),
    ],
)
def test_refusal_and_incomplete_typed_results_remain_unparsed(
    infomaniak_profile, finish_reason, message_fields, expected
):
    adapter, expected_model = infomaniak_profile
    payload = _structured_response(None, finish_reason=finish_reason, message_fields=message_fields)
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=payload)
        response = adapter.chat(
            [UserMessage("json")],
            product_id=12345,
            response_model=NestedPydanticResponse,
        )
        assert mocker.call_count == 1
        assert json.loads(mocker.last_request.text)["model"] == expected_model
    assert response.parsed_json is None
    assert response.parsed_model is None
    if expected == "refusal":
        assert response.refusal == "refused"
        assert response.incomplete_reason is None
    else:
        assert response.refusal is None
        assert response.incomplete_reason == "length"


@pytest.mark.unit
def test_glm_async_schema_reply_uses_public_infomaniak_route_and_parses(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from types import SimpleNamespace
    from llm_api_adapter.llms import async_streaming

    adapter = _glm_adapter()
    content = '{"contact":{"name":"Ada"}}'
    captured = []
    schema = portable_schema("inline_nested_object")

    def handler(request):
        captured.append(request)
        return httpx.Response(200, json=_structured_response(content), request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(async_streaming, "_require_httpx", lambda: SimpleNamespace(
        AsyncClient=lambda: client,
        TimeoutException=httpx.TimeoutException,
        HTTPStatusError=httpx.HTTPStatusError,
        RequestError=httpx.RequestError,
    ))

    async def run():
        try:
            return await adapter.achat(
                [UserMessage("json")], product_id=12345,
                json_schema=schema,
            )
        finally:
            await client.aclose()

    response = asyncio.run(run())
    assert len(captured) == 1
    request = captured[0]
    body = json.loads(request.content)
    assert str(request.url) == URL
    assert body["model"] == "zai-org/GLM-5.3-Flash"
    response_format = body["response_format"]
    assert response_format["type"] == "json_schema"
    json_schema = response_format["json_schema"]
    assert json_schema["name"] == "response"
    assert json_schema["strict"] is True
    assert json_schema["schema"] == INLINE_NESTED_OBJECT_SCHEMA
    assert response.parsed_json == {"contact": {"name": "Ada"}}
