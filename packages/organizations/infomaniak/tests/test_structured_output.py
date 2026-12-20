"""Infomaniak structured output wire and terminal behavior."""

from __future__ import annotations

import json

import pytest
import requests_mock

from llm_api_adapter.errors import JSONSchemaError
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from tests.fixtures.openai_compatible import chat_completion_response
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


def _for_organization(organization):
    return _kimi_adapter() if organization == "kimi" else _adapter()


def _structured_response(content, *, finish_reason="stop", message_fields=None):
    message = {"role": "assistant", "content": content}
    message.update(message_fields or {})
    return chat_completion_response(message=message, finish_reason=finish_reason)


@pytest.mark.unit
@pytest.mark.parametrize("organization", ["mistral", "kimi"])
def test_explicit_schema_and_typed_response_send_strict_nested_schema_and_parse(
    request, organization
):
    if organization == "kimi":
        request.getfixturevalue("infomaniak_kimi_profile")
    content = '{"contact":{"name":"Ada"}}'
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=_structured_response(content))
        adapter = _for_organization(organization)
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
    expected_model = "moonshotai/Kimi-K2.6" if organization == "kimi" else "mistralai/Mistral-Small-4-119B-2603"
    assert explicit_body["model"] == typed_body["model"] == expected_model


@pytest.mark.unit
@pytest.mark.parametrize(
    ("content", "use_response_model"),
    [("not json", False), ('{"contact":{"name":42}}', True)],
)
@pytest.mark.parametrize("organization", ["mistral", "kimi"])
def test_malformed_syntax_and_pydantic_invalid_value_raise_public_error(
    request, content, use_response_model, organization
):
    if organization == "kimi":
        request.getfixturevalue("infomaniak_kimi_profile")
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=_structured_response(content))
        with pytest.raises(JSONSchemaError):
            kwargs = (
                {"response_model": NestedPydanticResponse}
                if use_response_model
                else {"json_schema": INLINE_NESTED_OBJECT_SCHEMA}
            )
            _for_organization(organization).chat([UserMessage("json")], product_id=12345, **kwargs)
        assert mocker.call_count == 1
        expected = "moonshotai/Kimi-K2.6" if organization == "kimi" else "mistralai/Mistral-Small-4-119B-2603"
        assert json.loads(mocker.last_request.text)["model"] == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("finish_reason", "message_fields", "expected"),
    [
        ("stop", {"content": None, "refusal": "refused"}, "refusal"),
        ("length", {"content": '{"contact":{"name":"Ada"}}'}, "incomplete"),
    ],
)
@pytest.mark.parametrize("organization", ["mistral", "kimi"])
def test_refusal_and_incomplete_typed_results_remain_unparsed(
    request, finish_reason, message_fields, expected, organization
):
    if organization == "kimi":
        request.getfixturevalue("infomaniak_kimi_profile")
    payload = _structured_response(None, finish_reason=finish_reason, message_fields=message_fields)
    with requests_mock.Mocker() as mocker:
        mocker.post(URL, json=payload)
        response = _for_organization(organization).chat(
            [UserMessage("json")],
            product_id=12345,
            response_model=NestedPydanticResponse,
        )
        assert mocker.call_count == 1
        expected_model = "moonshotai/Kimi-K2.6" if organization == "kimi" else "mistralai/Mistral-Small-4-119B-2603"
        assert json.loads(mocker.last_request.text)["model"] == expected_model
    assert response.parsed_json is None
    assert response.parsed_model is None
    if expected == "refusal":
        assert response.refusal == "refused"
        assert response.incomplete_reason is None
    else:
        assert response.refusal is None
        assert response.incomplete_reason == "length"
