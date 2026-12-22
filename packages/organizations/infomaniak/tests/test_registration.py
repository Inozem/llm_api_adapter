from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_infomaniak.registry import ORGANIZATION_DATA
from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter
from tests.fixtures.openai_compatible import chat_completion_response


@pytest.mark.unit
def test_registered_glm_profile_catalogue_and_hosted_route(monkeypatch):
    model = ORGANIZATION_DATA["models"]["glm-5.3-flash"]
    assert model["provider_model"] == "zai-org/GLM-5.3-Flash"
    assert model["limits"] == {
        "context_window_tokens": 400000,
        "max_output_tokens": 400000,
    }
    assert model["pricing_tiers"] == [
        {"up_to_prompt_tokens": None, "input_per_1m": 0.1, "output_per_1m": 0.4}
    ]
    assert model["reasoning_capability"]["allowed_values"] == ["none", "high"]
    assert "request_rules" not in model
    response = Mock()
    response.json.return_value = chat_completion_response(content="glm hello")
    response.raise_for_status.return_value = None
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    facade = UniversalLLMAPIAdapter(
        organization="zai",
        service_provider="infomaniak",
        model="glm-5.3-flash",
        api_key="test-key",
    )
    result = facade.chat([UserMessage("hi")], product_id=42)
    assert result.content == "glm hello"
    assert facade.adapter.company == "zai"
    assert facade.adapter.service_provider == "infomaniak"
    assert facade.adapter.model_spec.provider_model == "zai-org/GLM-5.3-Flash"
    post.assert_called_once()
    assert post.call_args.args[0] == (
        "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"
    )
    assert post.call_args.kwargs["json"]["model"] == "zai-org/GLM-5.3-Flash"


@pytest.mark.unit
def test_registered_kimi_profile_catalogue_and_provisional_sdk_cap():
    model = ORGANIZATION_DATA["models"]["kimi-k2.6"]
    assert model["provider_model"] == "moonshotai/Kimi-K2.6"
    assert model["limits"] == {
        "context_window_tokens": 256000,
        "max_output_tokens": 256000,
    }
    assert model["pricing_tiers"] == [
        {
            "up_to_prompt_tokens": None,
            "input_per_1m": 0.6,
            "output_per_1m": 3.0,
        }
    ]
    assert model["request_rules"] == [
        {
            "handler": "restrict_tool_choice",
            "arguments": {"allowed_values": ["tool", "any", "none"]},
        }
    ]


@pytest.mark.unit
def test_registered_apertus_profile_catalogue_and_provisional_sdk_cap():
    model = ORGANIZATION_DATA["models"]["apertus-v1.5-70b"]
    assert model["provider_model"] == "swiss-ai/Apertus-v1.5-70B"
    assert model["serial_tool_calls"] is True
    assert model["limits"] == {
        "context_window_tokens": 100000,
        "max_output_tokens": 100000,
    }
    assert model["pricing_tiers"] == [
        {"up_to_prompt_tokens": None, "input_per_1m": 0.7, "output_per_1m": 2.5}
    ]


@pytest.mark.unit
def test_facade_sync_text_chat_uses_product_route_and_wire_model(monkeypatch):
    response = Mock()
    response.json.return_value = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    response.raise_for_status.return_value = None
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    facade = UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model="mistral-small-2603",
        api_key="test-key",
    )
    assert facade.adapter.company == "mistral"
    assert facade.adapter.service_provider == "infomaniak"
    direct_adapter = InfomaniakAdapter(model="mistral-small-2603", api_key="test-key")
    assert direct_adapter.company == "infomaniak"
    assert direct_adapter.service_provider == "infomaniak"
    assert direct_adapter.model_spec == facade.adapter.model_spec

    result = facade.chat([UserMessage("hi")], product_id="00042")

    assert result.content == "hello"
    post.assert_called_once()
    assert (
        post.call_args.args[0]
        == "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"
    )
    assert post.call_args.kwargs["json"]["model"] == (
        "mistralai/Mistral-Small-4-119B-2603"
    )


@pytest.mark.unit
def test_facade_sync_text_chat_uses_isolated_kimi_profile(
    monkeypatch, infomaniak_kimi_profile
):
    response = Mock()
    response.json.return_value = {
        "id": "chatcmpl-kimi-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "kimi hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    response.raise_for_status.return_value = None
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    facade = UniversalLLMAPIAdapter(
        organization="kimi",
        service_provider="infomaniak",
        model="kimi-k2.6",
        api_key="test-key",
    )

    result = facade.chat([UserMessage("hi")], product_id="00042")

    assert facade.adapter.company == "kimi"
    assert facade.adapter.service_provider == "infomaniak"
    assert facade.adapter.model_spec is infomaniak_kimi_profile
    assert result.content == "kimi hello"
    post.assert_called_once()
    assert (
        post.call_args.args[0]
        == "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"
    )
    assert post.call_args.kwargs["json"]["model"] == "moonshotai/Kimi-K2.6"


@pytest.mark.unit
def test_facade_sync_text_chat_uses_isolated_apertus_profile(
    monkeypatch, infomaniak_apertus_profile
):
    assert infomaniak_apertus_profile.provider_model == "swiss-ai/Apertus-v1.5-70B"
    capability_behaviors = {
        exception.capability_id: exception.behavior_id
        for exception in infomaniak_apertus_profile.capability_exceptions
    }
    assert capability_behaviors["tool_choice_named"] == "rejected_before_transport"
    assert capability_behaviors["tool_choice_any"] == "rejected_before_transport"
    assert infomaniak_apertus_profile.reasoning_capability.allowed_values == (
        "none",
        "high",
    )
    assert infomaniak_apertus_profile.request_rules.allowed_tool_choice_modes == (
        frozenset({"auto", "none"})
    )
    response = Mock()
    response.json.return_value = chat_completion_response(content="apertus hello")
    response.raise_for_status.return_value = None
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    facade = UniversalLLMAPIAdapter(
        organization="swiss-ai",
        service_provider="infomaniak",
        model="apertus-v1.5-70b",
        api_key="test-key",
    )

    result = facade.chat(
        [UserMessage("hi")],
        product_id="00042",
        tools=[
            ToolSpec(
                name="lookup",
                description="Look up a value.",
                json_schema={"type": "object", "properties": {}, "required": []},
            )
        ],
        tool_choice="auto",
        parallel_tool_calls=False,
    )

    assert facade.adapter.company == "swiss-ai"
    assert facade.adapter.service_provider == "infomaniak"
    assert facade.adapter.model_spec is infomaniak_apertus_profile
    assert result.content == "apertus hello"
    post.assert_called_once()
    assert post.call_args.args[0] == (
        "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions"
    )
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "swiss-ai/Apertus-v1.5-70B"
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is False
