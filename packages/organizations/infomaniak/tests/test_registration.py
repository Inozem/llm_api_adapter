from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter
from llm_api_adapter.llm_registry.llm_registry import ModelSpec
from llm_api_adapter_infomaniak import registry
from tests.fixtures.openai_compatible import chat_completion_response


@pytest.mark.unit
def test_infomaniak_catalogue_policy_is_strict_and_exact(monkeypatch):
    rows = {
        "first-exact-id": {
            "parallel_tool_calls_allowed": True,
            "limits": {"context_window_tokens": 1000, "max_output_tokens": 100},
            "pricing_tiers": [
                {
                    "up_to_prompt_tokens": None,
                    "input_per_1m": 1.0,
                    "output_per_1m": 2.0,
                }
            ],
        },
        "second-exact-id": {
            "provider_model": "provider/wire-id",
            "parallel_tool_calls_allowed": False,
            "request_rules": [
                {
                    "handler": "restrict_tool_choice",
                    "arguments": {"allowed_values": ["auto", "none"]},
                }
            ],
            "limits": {"context_window_tokens": 1000, "max_output_tokens": 100},
            "pricing_tiers": [
                {
                    "up_to_prompt_tokens": None,
                    "input_per_1m": 1.0,
                    "output_per_1m": 2.0,
                }
            ],
        },
        "omitted-policy-id": {},
    }
    policies = registry._parse_parallel_tool_calls_allowed({"models": rows})
    assert policies == {"first-exact-id": True, "second-exact-id": False}

    parsed_model = ModelSpec.from_dict(
        "second-exact-id",
        rows["second-exact-id"],
        request_rule_registry=registry.MODEL_METADATA.request_rule_registry,
    )
    assert parsed_model.provider_model == "provider/wire-id"
    assert parsed_model.request_rules.allowed_tool_choice_modes == frozenset(
        {"auto", "none"}
    )

    monkeypatch.setattr(registry, "_parallel_tool_calls_allowed", policies)
    assert registry._model_parallel_tool_calls_allowed("first-exact-id") is True
    assert registry._model_parallel_tool_calls_allowed("second-exact-id") is False
    assert registry._model_parallel_tool_calls_allowed("omitted-policy-id") is None
    assert registry._model_parallel_tool_calls_allowed("unknown-id") is None
    assert registry._model_parallel_tool_calls_allowed(parsed_model.provider_model) is None


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, 0, 1, "true", "false", [], {}])
def test_infomaniak_parallel_tool_policy_rejects_non_booleans(value):
    with pytest.raises(ValueError, match="parallel_tool_calls_allowed") as error:
        registry._parse_parallel_tool_calls_allowed(
            {"models": {"bad-exact-id": {"parallel_tool_calls_allowed": value}}}
        )
    assert "bad-exact-id" in str(error.value)


@pytest.mark.unit
def test_facade_sync_text_chat_uses_product_route_and_wire_model(monkeypatch):
    assert registry._model_parallel_tool_calls_allowed("mistral-small-2603") is None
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
    assert registry._model_parallel_tool_calls_allowed("kimi-k2.6") is None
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
    assert registry._model_parallel_tool_calls_allowed("apertus-v1.5-70b") is False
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
