"""Characterize model-specific request rules before moving them to the registry."""

from __future__ import annotations

import warnings

import pytest

from src.llm_api_adapter.llms.anthropic.async_client import ClaudeAsyncClient
from src.llm_api_adapter.llms.anthropic.sync_client import ClaudeSyncClient
from src.llm_api_adapter.llms.google.async_client import GeminiAsyncClient
from src.llm_api_adapter.llms.google.sync_client import GeminiSyncClient
from src.llm_api_adapter.llms.openai.async_client import OpenAIAsyncClient
from src.llm_api_adapter.llms.openai.sync_client import OpenAISyncClient


OPENAI_CLIENTS = (OpenAISyncClient, OpenAIAsyncClient)
ANTHROPIC_CLIENTS = (ClaudeSyncClient, ClaudeAsyncClient)
GOOGLE_CLIENTS = (GeminiSyncClient, GeminiAsyncClient)


def _captured_warnings():
    return warnings.catch_warnings(record=True)


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_selects_the_api_variant_for_each_model_family(client_class):
    client = client_class(api_key="test_api_key")

    assert client._should_use_responses_api("gpt-5.2") is True
    assert client._should_use_responses_api("gpt-6.3-astra") is True
    assert client._should_use_responses_api("gpt-6.2-astra") is True
    assert client._should_use_responses_api("gpt-6.2-sol") is True
    assert client._should_use_responses_api("gpt-4o") is False


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_custom_endpoint_keeps_official_model_selection_and_request_rules(
    client_class,
):
    client = client_class(api_key="test_api_key", endpoint="http://localhost:8000/v1")

    assert client._should_use_responses_api("gpt-5.2") is True
    assert client._prepare_chat_payload_for_model(
        "gpt-4.1-mini", {"messages": [], "max_tokens": 256}
    ) == {
        "model": "gpt-4.1-mini",
        "messages": [],
        "max_completion_tokens": 256,
    }


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_snapshot_uses_its_registered_base_api_variant(client_class):
    client = client_class(api_key="test_api_key")

    assert client._should_use_responses_api("gpt-5.2-2025-12-11") is True


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_does_not_assume_an_api_variant_for_unregistered_models(client_class):
    client = client_class(api_key="test_api_key")

    assert client._should_use_responses_api("gpt-5.2-unregistered") is False


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_renames_max_tokens_for_chat_completions_models(client_class):
    client = client_class(api_key="test_api_key")

    payload = client._prepare_chat_payload_for_model(
        "gpt-4.1-mini",
        {"messages": [], "max_tokens": 256},
    )

    assert payload["max_completion_tokens"] == 256
    assert "max_tokens" not in payload


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_snapshot_uses_its_registered_base_payload_rules(client_class):
    client = client_class(api_key="test_api_key")

    payload = client._prepare_chat_payload_for_model(
        "gpt-4.1-2025-04-14",
        {"messages": [], "max_tokens": 256},
    )

    assert payload["max_completion_tokens"] == 256
    assert "max_tokens" not in payload


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_converts_a_forced_reasoning_default_to_minimum(client_class):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_responses_payload_for_model(
            "gpt-6.2-sol",
            {"reasoning_effort": "none"},
        )

    assert payload["reasoning"] == {"effort": "low"}
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_preserves_native_none_when_registry_allows_it(client_class):
    client = client_class(api_key="test_api_key")

    payload = client._prepare_responses_payload_for_model(
        "gpt-5.6-sol",
        {"reasoning_effort": "none"},
    )

    assert payload["reasoning"] == {"effort": "none"}


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize(
    "model",
    (
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6-astra",
        "gpt-6.1-sol",
    ),
)
def test_openai_maps_unsupported_none_to_the_first_native_effort(
    client_class, model
):
    client = client_class(api_key="test_api_key")

    payload = client._prepare_responses_payload_for_model(
        model,
        {"reasoning_effort": "none"},
    )

    assert payload["reasoning"] == {"effort": "low"}


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("model", ("gpt-6-sol", "gpt-6-luna"))
def test_openai_gpt6_cost_models_keep_sampling_when_reasoning_is_disabled(
    client_class,
    model,
):
    client = client_class(api_key="test_api_key")

    payload = client._prepare_responses_payload_for_model(
        model,
        {"reasoning_effort": "none", "temperature": 0.2, "top_p": 0.2},
    )

    assert payload["reasoning"] == {"effort": "none"}
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.2


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("model", ("gpt-6-sol", "gpt-6-luna"))
def test_openai_gpt6_cost_models_omit_sampling_when_reasoning_is_enabled(
    client_class,
    model,
):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_responses_payload_for_model(
            model,
            {"reasoning_effort": "medium", "temperature": 0.2, "top_p": 0.2},
        )

    assert payload["reasoning"] == {"effort": "medium"}
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert {str(warning.message).split("'")[1] for warning in caught} == {
        "temperature",
        "top_p",
    }


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_silently_omits_default_top_p_for_gpt5(client_class):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_responses_payload_for_model(
            "gpt-5.2",
            {"top_p": 1.0},
        )

    assert "top_p" not in payload
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_warns_once_when_omitting_non_default_top_p_for_gpt5(client_class):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_responses_payload_for_model(
            "gpt-5.2",
            {"top_p": 0.2},
        )

    assert "top_p" not in payload
    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert "top_p" in str(caught[0].message)
    assert "gpt-5.2" in str(caught[0].message)


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_silently_omits_default_unsupported_temperature(client_class):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_responses_payload_for_model(
            "gpt-6.2-sol",
            {"temperature": 1.0},
        )

    assert "temperature" not in payload
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_openai_warns_once_when_omitting_non_default_unsupported_temperature(
    client_class,
):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_responses_payload_for_model(
            "gpt-6.2-sol",
            {"temperature": 0.2},
        )

    assert "temperature" not in payload
    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert "temperature" in str(caught[0].message)
    assert "gpt-6.2-sol" in str(caught[0].message)


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize(
    "model",
    (
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6-astra",
        "gpt-6.1-sol",
    ),
)
def test_openai_warns_when_omitting_unsupported_sampling_parameters(
    client_class, model
):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always", UserWarning)
        payload = client._prepare_responses_payload_for_model(
            model,
            {"temperature": 0.2, "top_p": 0.2},
        )

    assert "temperature" not in payload
    assert "top_p" not in payload
    assert len(caught) == 2
    assert {str(warning.message).split("'")[1] for warning in caught} == {
        "temperature",
        "top_p",
    }
    assert all(model in str(warning.message) for warning in caught)


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
def test_anthropic_silently_omits_default_top_p_for_haiku_4_5(client_class):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_chat_payload_for_model(
            "claude-haiku-4-5",
            {"messages": [], "top_p": 1.0},
        )

    assert "top_p" not in payload
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
def test_anthropic_snapshot_uses_its_registered_base_payload_rules(client_class):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_chat_payload_for_model(
            "claude-haiku-4-5-20251001",
            {"messages": [], "top_p": 1.0},
        )

    assert "top_p" not in payload
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
def test_anthropic_warns_once_when_omitting_non_default_top_p_for_haiku_4_5(
    client_class,
):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_chat_payload_for_model(
            "claude-haiku-4-5",
            {"messages": [], "top_p": 0.2},
        )

    assert "top_p" not in payload
    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert "top_p" in str(caught[0].message)
    assert "claude-haiku-4-5" in str(caught[0].message)


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("model", ("claude-haiku-5-5", "claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6"))
def test_anthropic_new_models_drop_sampling_and_low_level_top_k(client_class, model):
    client = client_class(api_key="test_api_key")
    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_chat_payload_for_model(
            model,
            {"messages": [], "temperature": 1.0, "top_p": 1.0, "top_k": None},
        )
    assert not {"temperature", "top_p", "top_k"}.intersection(payload)
    assert payload["model"] == model
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("model", ("claude-haiku-5-5", "claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6"))
def test_anthropic_new_models_warn_when_dropping_non_default_sampling_and_top_k(
    client_class, model
):
    client = client_class(api_key="test_api_key")
    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_chat_payload_for_model(
            model,
            {"messages": [], "temperature": 0.2, "top_p": 0.2, "top_k": 32},
        )
    assert not {"temperature", "top_p", "top_k"}.intersection(payload)
    assert [str(warning.message).split("'")[1] for warning in caught] == [
        "temperature", "top_p", "top_k"
    ]


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
def test_anthropic_adaptive_effort_disabled_reasoning_and_capture(client_class):
    client = client_class(api_key="test_api_key")
    model = "claude-haiku-5-5"

    default_capture = client._prepare_chat_payload_for_model(
        model,
        {"messages": [], "is_adaptive_thinking": True, "capture_reasoning": True},
    )
    assert default_capture["thinking"] == {
        "type": "adaptive", "display": "summarized"
    }

    explicit_effort = client._prepare_chat_payload_for_model(
        model,
        {
            "messages": [], "is_adaptive_thinking": True, "effort": "high",
            "capture_reasoning": True,
            "output_config": {"format": {"type": "json_schema", "schema": {}}},
        },
    )
    assert explicit_effort["thinking"] == {
        "type": "adaptive", "display": "summarized"
    }
    assert explicit_effort["output_config"] == {
        "format": {"type": "json_schema", "schema": {}}, "effort": "high"
    }

    disabled = client._prepare_chat_payload_for_model(
        model,
        {
            "messages": [], "is_adaptive_thinking": True, "effort": "none",
            "capture_reasoning": True,
            "output_config": {"format": {"type": "json_schema", "schema": {}},
                              "effort": "max"},
        },
    )
    assert disabled["thinking"] == {"type": "disabled"}
    assert disabled["output_config"] == {
        "format": {"type": "json_schema", "schema": {}}
    }


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("model", ("claude-opus-4-8", "claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6"))
def test_anthropic_adaptive_models_keep_default_thinking_omitted(client_class, model):
    client = client_class(api_key="test_api_key")
    payload = client._prepare_chat_payload_for_model(
        model,
        {"messages": [], "is_adaptive_thinking": True},
    )
    assert payload["model"] == model
    assert "thinking" not in payload


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("effort", ("low", "medium", "high", "xhigh", "max"))
def test_claude_fable_5_2_preserves_explicit_adaptive_effort(client_class, effort):
    client = client_class(api_key="test_api_key")

    payload = client._prepare_chat_payload_for_model(
        "claude-fable-5-2",
        {
            "messages": [],
            "is_adaptive_thinking": True,
            "effort": effort,
            "output_config": {"format": {"type": "json_schema", "schema": {}}},
        },
    )

    assert payload["thinking"] == {"type": "adaptive"}
    assert payload["output_config"]["effort"] == effort


@pytest.mark.unit
@pytest.mark.parametrize("client_class", ANTHROPIC_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("model", ("claude-opus-5-6", "claude-sonnet-5-6"))
@pytest.mark.parametrize("effort", ("low", "medium", "high", "xhigh", "max"))
def test_claude_56_preserves_explicit_adaptive_effort(client_class, model, effort):
    client = client_class(api_key="test_api_key")
    payload = client._prepare_chat_payload_for_model(
        model,
        {"messages": [], "is_adaptive_thinking": True, "effort": effort},
    )
    assert payload["model"] == model
    assert payload["thinking"] == {"type": "adaptive"}
    assert payload["output_config"]["effort"] == effort


@pytest.mark.unit
@pytest.mark.parametrize("client_class", GOOGLE_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize("max_output_tokens", (None, 256))
def test_google_preserves_supported_max_output_tokens_for_current_model(
    client_class, max_output_tokens
):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_chat_payload_for_model(
            "gemini-3.8-flash",
            {"generationConfig": {"maxOutputTokens": max_output_tokens}},
        )

    assert payload["generationConfig"]["maxOutputTokens"] == max_output_tokens
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize("client_class", GOOGLE_CLIENTS, ids=("sync", "async"))
@pytest.mark.parametrize(
    "model_name",
    ("gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-helium"),
)
@pytest.mark.parametrize(
    ("sampling", "expected_warnings"),
    [
        ({"temperature": 1.0, "topP": 1.0}, 0),
        ({"temperature": 0.5, "topP": 0.8}, 2),
    ],
    ids=("provider-defaults", "non-default-values"),
)
def test_google_reasoning_models_omit_unsupported_sampling_for_both_clients(
    client_class,
    model_name,
    sampling,
    expected_warnings,
):
    client = client_class(api_key="test_api_key")

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        payload = client._prepare_chat_payload_for_model(
            model_name,
            {
                "messages": [],
                "generationConfig": {
                    "temperature": sampling["temperature"],
                    "topP": sampling["topP"],
                },
            },
        )

    assert "temperature" not in payload["generationConfig"]
    assert "topP" not in payload["generationConfig"]
    assert len(caught) == expected_warnings
    if expected_warnings:
        assert all(warning.category is UserWarning for warning in caught)
        assert all(model_name in str(warning.message) for warning in caught)


@pytest.mark.unit
@pytest.mark.parametrize("client_class", OPENAI_CLIENTS, ids=("sync", "async"))
def test_official_openai_profiles_keep_registered_native_behavior(client_class):
    client = client_class(api_key="test_api_key")

    assert client.endpoint == "https://api.openai.com/v1"
    assert not hasattr(client, "_official_behavior_enabled")
    assert client._should_use_responses_api("gpt-5.2") is True
    assert client._should_use_responses_api("gpt-5.2-2025-12-11") is True
    assert client._should_use_responses_api("gpt-4.1-mini") is False
    assert client._prepare_chat_payload_for_model(
        "gpt-4.1-mini",
        {"messages": [], "max_tokens": 256},
    ) == {
        "model": "gpt-4.1-mini",
        "messages": [],
        "max_completion_tokens": 256,
    }

    with _captured_warnings() as caught:
        warnings.simplefilter("always")
        reasoning_payload = client._prepare_responses_payload_for_model(
            "gpt-6.2-sol",
            {"reasoning_effort": "none"},
        )
    assert reasoning_payload["reasoning"] == {"effort": "low"}
    assert caught == []
