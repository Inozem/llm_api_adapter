from dataclasses import fields
from inspect import signature

import pytest

from src.llm_api_adapter.llms.openai.async_client import OpenAIAsyncClient
from src.llm_api_adapter.llms.openai.sync_client import OpenAISyncClient
from src.llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from src.llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
)


CLIENTS = (OpenAISyncClient, OpenAIAsyncClient)
COMPATIBLE_CLIENTS = (OpenAICompatibleSyncClient, OpenAICompatibleAsyncClient)


@pytest.mark.unit
@pytest.mark.parametrize("client_class", CLIENTS, ids=("sync", "async"))
def test_native_client_constructor_repr_equality_and_policy_are_unchanged(client_class):
    parameters = tuple(signature(client_class).parameters)
    assert parameters == ("api_key", "endpoint", "transport")

    left = client_class(api_key="test_api_key")
    right = client_class(api_key="test_api_key")
    assert left == right
    assert "official_behavior" not in repr(left)
    assert not hasattr(left, "_official_behavior_enabled")
    assert not hasattr(left, "_set_official_behavior_enabled")
    assert left.endpoint == "https://api.openai.com/v1"
    assert left._should_use_responses_api("gpt-5.2") is True
    assert left._should_use_responses_api("gpt-4.1-mini") is False
    left._set_api_variant("chat_completions")
    assert left._should_use_responses_api("gpt-5.2") is True
    assert left._should_use_responses_api("gpt-4.1-mini") is False


@pytest.mark.unit
@pytest.mark.parametrize(
    "client_class", COMPATIBLE_CLIENTS, ids=("sync", "async")
)
def test_compatible_route_override_is_private_and_instance_local(client_class):
    chat_client = client_class(
        api_key="test_api_key", endpoint="https://local.test/v1"
    )
    responses_client = client_class(
        api_key="test_api_key", endpoint="https://local.test/v1"
    )
    default_client = client_class(
        api_key="test_api_key", endpoint="https://local.test/v1"
    )
    route_field = next(
        item for item in fields(client_class) if item.name == "_api_variant_override"
    )

    assert not route_field.init
    assert not route_field.repr
    assert not route_field.compare
    assert chat_client == responses_client == default_client
    assert "responses" not in repr(chat_client)

    chat_client._set_api_variant("chat_completions")
    responses_client._set_api_variant("responses")
    assert chat_client._should_use_responses_api("vendor/arbitrary-model") is False
    assert responses_client._should_use_responses_api("vendor/arbitrary-model") is True
    assert default_client._should_use_responses_api("vendor/arbitrary-model") is False
    assert chat_client == responses_client == default_client
    assert "responses" not in repr(responses_client)
