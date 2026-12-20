from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_infomaniak.adapter import InfomaniakAdapter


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
