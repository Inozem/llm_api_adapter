from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter
from llm_api_adapter.llm_registry.llm_registry import ModelSpec
from llm_api_adapter_infomaniak import registry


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
