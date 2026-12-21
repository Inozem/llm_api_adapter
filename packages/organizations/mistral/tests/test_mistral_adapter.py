"""Contract tests for the official direct Mistral adapter."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
CORE_SOURCE = REPOSITORY_ROOT / "src"
PACKAGE_SOURCE = PACKAGE_ROOT / "src"
HOSTED_GLM_CASES = (
    ("glm-5.4", "zai-glm-5-4", 1.4, 0.18, 4.4),
    ("glm-5.3-flash", "zai-glm-5-3-flash", 0.15, 0.03, 0.50),
)
for source in (str(PACKAGE_SOURCE), str(CORE_SOURCE), str(REPOSITORY_ROOT)):
    if source not in sys.path:
        sys.path.insert(0, source)

import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.universal_adapter as universal_module
import llm_api_adapter_mistral.clients.async_client as mistral_async_client_module
import llm_api_adapter_mistral.clients.sync_client as mistral_sync_client_module
from llm_api_adapter_mistral.errors import MISTRAL_ERROR_POLICY
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIAuthorizationError,
    LLMAPITokenLimitError,
    JSONSchemaError,
)
from llm_api_adapter.llm_registry.llm_registry import (
    OrganizationModelMetadata,
    RegistrySpec,
    resolve_metered_operation_spec,
    resolve_model_spec,
)
from llm_api_adapter.llm_registry.reasoning import resolve_reasoning_level
from llm_api_adapter.llms.transports import JSONResponse, SSEEvent
from llm_api_adapter.llms.httpx_transport import HttpxSyncTransport
from llm_api_adapter.llms.requests_transport import RequestsSyncTransport
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.responses.reasoning_event import ReasoningEvent
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_mistral.adapter import MistralAdapter
from llm_api_adapter_mistral.plugin import PLUGIN
from tests.fixtures.structured_output import (
    FLAT_OBJECT_SCHEMA,
    NESTED_PYDANTIC_RESPONSE_JSON,
    NestedPydanticResponse,
)


class FakeSyncTransport:
    def __init__(self, response: dict, events=(), responses=None) -> None:
        self.response = response
        self.responses = list(responses or [])
        self.events = list(events)
        self.requests = []
        self.stream_requests = []

    def post_json(self, request, *, http_error_handler=None):
        self.requests.append(request)
        response = self.responses.pop(0) if self.responses else self.response
        return JSONResponse(response)

    def post_sse(
        self,
        request,
        *,
        http_error_handler=None,
        stream_error_handler=None,
    ):
        self.stream_requests.append(request)
        return iter(self.events)


def _assert_no_continuation_fields(payload: dict, previous_response_id: str) -> None:
    assert previous_response_id not in repr(payload)

    def payload_keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield str(key)
                yield from payload_keys(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from payload_keys(child)

    def is_continuation_key(key: str) -> bool:
        normalized = "".join(
            character.lower() for character in key if character.isalnum()
        )
        return "continu" in normalized or (
            "previous" in normalized and "response" in normalized
        )

    assert not any(is_continuation_key(key) for key in payload_keys(payload))


def _mistral_large_4_messages():
    return [
        UserMessage("Typed user message"),
        {"role": "assistant", "content": "Dict assistant message"},
        UserMessage("Typed follow-up"),
    ]


def _mistral_large_4_expected_messages():
    return [
        {"role": "user", "content": "Typed user message"},
        {"role": "assistant", "content": "Dict assistant message"},
        {"role": "user", "content": "Typed follow-up"},
    ]


def _assert_mistral_large_4_recognized(adapter, caught_warnings, caplog):
    assert adapter.adapter.model_spec is not None
    assert adapter.adapter.model_spec.name == "mistral-large-4"
    assert not any(
        "mistral-large-4" in str(item.message)
        and "not verified" in str(item.message)
        for item in caught_warnings
    )
    assert not any(
        record.levelno >= logging.WARNING
        and "Unverified model used: mistral-large-4" in record.getMessage()
        for record in caplog.records
    )


def _assert_large_4_reasoning_payload_parity(
    sync_transport: FakeSyncTransport,
    async_calls: list[tuple[str, dict[str, Any]]],
    expected_provider_value: str | None,
) -> None:
    sync_payload = sync_transport.requests[0].payload
    async_payload = async_calls[0][1]["payload"]
    assert sync_payload == async_payload
    assert sync_payload["reasoning"]["effort"] == expected_provider_value


def _assert_hosted_glm_profile(
    adapter, model_registry, model, wire_model, input_rate, cache_rate, output_rate
):
    model_spec = resolve_model_spec(
        model_registry,
        "mistral",
        model,
    )

    assert model_spec is not None
    assert model_spec.provider_model == wire_model
    assert adapter.adapter.model_spec is model_spec
    assert adapter.adapter.pricing is not None
    assert adapter.adapter.pricing.currency == "USD"
    assert adapter.adapter.pricing.tiers == model_spec.pricing_tiers.tiers
    assert len(adapter.adapter.pricing.tiers) == 1
    tier = adapter.adapter.pricing.tiers[0]
    assert tier.in_per_token == pytest.approx(input_rate / 1_000_000)
    assert tier.cache_read_in_per_token == pytest.approx(cache_rate / 1_000_000)
    assert tier.out_per_token == pytest.approx(output_rate / 1_000_000)


@pytest.mark.unit
def test_mistral_large_4_registered_metadata_and_standard_pricing(mistral_runtime):
    model_spec = resolve_model_spec(
        mistral_runtime,
        "mistral",
        "mistral-large-4",
    )

    assert model_spec is not None
    assert model_spec.name == "mistral-large-4"
    assert model_spec.limits.context_window_tokens == 1_048_576
    # The output field is the shared input-plus-output budget upper bound from
    # the provider constraint, not a separately published generation maximum.
    assert model_spec.limits.max_output_tokens == 1_048_576
    assert model_spec.pricing_tiers.currency == "USD"
    assert len(model_spec.pricing_tiers.tiers) == 1
    tier = model_spec.pricing_tiers.tiers[0]
    assert tier.up_to_prompt_tokens is None
    assert tier.in_per_token == pytest.approx(0.70 / 1_000_000)
    assert tier.out_per_token == pytest.approx(2.10 / 1_000_000)
    assert tier.cache_read_in_per_token == pytest.approx(0.07 / 1_000_000)
    assert model_spec.provider_model == "mistral-large-4-0"
    assert tier.cache_write_in_per_token is None
    assert model_spec.request_rules.rules == ()
    assert model_spec.reasoning_capability is not None
    assert model_spec.reasoning_capability.allowed_values == ("low", "medium", "high")
    assert any(
        item.capability_id == "reasoning_control"
        and item.behavior_id == "none_falls_back_to_minimum"
        for item in model_spec.capability_exceptions
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "input_rate", "cache_rate", "output_rate"),
    [
        ("mistral-5-nano", 0.105, 0.0125, 0.30),
        ("mistral-5-flash", 0.21, 0.025, 0.60),
    ],
)
def test_mistral_5_preview_profiles_and_pricing(
    mistral_runtime, model, input_rate, cache_rate, output_rate
):
    model_spec = resolve_model_spec(mistral_runtime, "mistral", model)

    assert model_spec is not None
    assert model_spec.provider_model is None
    assert model_spec.limits.context_window_tokens == 1_048_576
    assert model_spec.limits.max_output_tokens == 256_000
    assert model_spec.reasoning_capability is not None
    assert model_spec.reasoning_capability.allowed_values == ("low", "high", "max")
    assert len(model_spec.pricing_tiers.tiers) == 1
    tier = model_spec.pricing_tiers.tiers[0]
    assert tier.up_to_prompt_tokens is None
    assert tier.in_per_token == pytest.approx(input_rate / 1_000_000)
    assert tier.cache_read_in_per_token == pytest.approx(cache_rate / 1_000_000)
    assert tier.out_per_token == pytest.approx(output_rate / 1_000_000)

    adapter = UniversalLLMAPIAdapter(
        organization="mistral", model=model, api_key="mistral-test-key"
    )
    transport = FakeSyncTransport(
        {
            "id": "resp-mistral-5-preview",
            "model": model,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello."}],
                }
            ],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "input_tokens_details": {"cached_tokens": 20},
            },
        }
    )
    adapter.adapter._sync_transport = transport
    response = adapter.chat(
        [{"role": "user", "content": "Say hello."}], reasoning_level="max"
    )

    request = transport.requests[0]
    assert request.url == "https://api.mistral.ai/v1/responses"
    assert request.payload["model"] == model
    assert request.payload["reasoning"]["effort"] == "max"
    assert response.content == "Hello."
    assert response.cost_input == pytest.approx(80 * input_rate / 1_000_000 + 20 * cache_rate / 1_000_000)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "wire_model", "input_rate", "cache_rate", "output_rate"),
    HOSTED_GLM_CASES,
)
def test_mistral_catalogue_owns_hosted_glm_profile(
    mistral_runtime, model, wire_model, input_rate, cache_rate, output_rate
):
    model_spec = resolve_model_spec(
        mistral_runtime,
        "mistral",
        model,
    )

    assert model_spec is not None
    assert model_spec.name == model
    assert model_spec.limits.context_window_tokens == 1_048_576
    assert model_spec.limits.max_output_tokens == 128_000
    assert model_spec.pricing_tiers.currency == "USD"
    assert len(model_spec.pricing_tiers.tiers) == 1
    tier = model_spec.pricing_tiers.tiers[0]
    assert tier.up_to_prompt_tokens is None
    assert tier.in_per_token == pytest.approx(input_rate / 1_000_000)
    assert tier.cache_read_in_per_token == pytest.approx(cache_rate / 1_000_000)
    assert tier.out_per_token == pytest.approx(output_rate / 1_000_000)
    assert tier.cache_write_in_per_token is None
    assert model_spec.reasoning_capability is not None
    assert model_spec.reasoning_capability.allowed_values == ("low", "high", "max")
    assert model_spec.provider_model == wire_model


@pytest.mark.integration
@pytest.mark.parametrize(
    ("model", "wire_model", "input_rate", "cache_rate", "output_rate"),
    HOSTED_GLM_CASES,
)
def test_hosted_glm_adapter_uses_mistral_profile_and_pricing(
    mistral_runtime, model, wire_model, input_rate, cache_rate, output_rate
):
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        service_provider="mistral",
        model=model,
        api_key="mistral-test-key",
    )

    _assert_hosted_glm_profile(
        adapter,
        mistral_runtime,
        model,
        wire_model,
        input_rate,
        cache_rate,
        output_rate,
    )


@pytest.mark.unit
def test_mistral_catalogue_owns_hosted_deepseek_flash_profile(mistral_runtime):
    model_spec = resolve_model_spec(mistral_runtime, "mistral", "deepseek-v4-1-flash-1017")

    assert model_spec is not None
    assert model_spec.provider_model is None
    assert model_spec.limits.context_window_tokens == 1_048_576
    assert model_spec.limits.max_output_tokens == 128_000
    assert model_spec.pricing_tiers.currency == "USD"
    assert len(model_spec.pricing_tiers.tiers) == 1
    tier = model_spec.pricing_tiers.tiers[0]
    assert tier.up_to_prompt_tokens is None
    assert tier.in_per_token == pytest.approx(0.3 / 1_000_000)
    assert tier.out_per_token == pytest.approx(1.2 / 1_000_000)
    assert tier.cache_read_in_per_token == pytest.approx(0.007 / 1_000_000)
    assert tier.cache_write_in_per_token is None
    assert model_spec.reasoning_capability.allowed_values == (
        "none",
        "low",
        "high",
        "max",
    )
    assert resolve_reasoning_level(model_spec, "none").provider_value == "none"
    for level in ("low", "high", "max"):
        assert resolve_reasoning_level(model_spec, level).provider_value == level


def _assert_hosted_deepseek_flash_usage_and_cost(response):
    assert response.currency == "USD"
    assert response.usage is not None
    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 10
    assert response.usage.total_tokens == 110
    assert response.usage.cached_tokens == 20
    assert response.usage.cache_write_tokens is None
    assert response.cost_input == pytest.approx(0.00002414)
    assert response.cost_output == pytest.approx(0.000012)
    assert response.cost_total == pytest.approx(0.00003614)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("transport", "transport_class", "streaming"),
    [
        (transport, transport_class, streaming)
        for transport, transport_class in (
            ("requests", RequestsSyncTransport),
            ("httpx", HttpxSyncTransport),
        )
        for streaming in (False, True)
    ],
    ids=["requests-chat", "requests-stream", "httpx-chat", "httpx-stream"],
)
def test_hosted_deepseek_flash_uses_mistral_sync_route(
    mistral_runtime: RegistrySpec,
    transport: str,
    transport_class: type[RequestsSyncTransport] | type[HttpxSyncTransport],
    streaming: bool,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="deepseek",
        service_provider="mistral",
        model="deepseek-v4-1-flash-1017",
        api_key="mistral-test-key",
        transport=transport,
    )
    assert isinstance(adapter.adapter._sync_transport, transport_class)
    wire_model = "deepseek-v4-1-flash-1017"
    fake_transport = FakeSyncTransport(
        {
            "id": "cmpl-hosted-deepseek-sync",
            "model": wire_model,
            "choices": [{"message": {"content": "Hosted response."}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
        },
        events=[
            SSEEvent(
                event=None,
                data={
                    "id": "cmpl-hosted-deepseek-stream",
                    "model": wire_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Hosted stream."},
                            "finish_reason": "stop",
                        }
                    ],
                },
            ),
            SSEEvent(
                event=None,
                data={
                    "id": "cmpl-hosted-deepseek-stream",
                    "model": wire_model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 10,
                        "total_tokens": 110,
                        "prompt_tokens_details": {"cached_tokens": 20},
                    },
                },
            ),
        ],
    )
    adapter.adapter._sync_transport = fake_transport

    if streaming:
        completed = []
        assert list(
            adapter.stream_chat(
                [{"role": "user", "content": "Say hello."}],
                on_done=completed.append,
            )
        ) == ["Hosted stream."]
        request = fake_transport.stream_requests[0]
        assert request.payload["reasoning"]["effort"] == "none"
        assert completed[0].response_id == "cmpl-hosted-deepseek-stream"
        _assert_hosted_deepseek_flash_usage_and_cost(completed[0])
    else:
        response = adapter.chat([{"role": "user", "content": "Say hello."}])
        request = fake_transport.requests[0]
        assert response.response_id == "cmpl-hosted-deepseek-sync"
        assert request.payload["reasoning"]["effort"] == "none"
        _assert_hosted_deepseek_flash_usage_and_cost(response)

    assert adapter.organization == "deepseek"
    assert adapter.service_provider == adapter.adapter.service_provider == "mistral"
    assert adapter.model == adapter.adapter.model == "deepseek-v4-1-flash-1017"
    assert request.url == "https://api.mistral.ai/v1/responses"
    assert request.headers_dict()["Authorization"] == "Bearer mistral-test-key"
    assert request.payload["model"] == wire_model
    assert adapter.adapter.model_spec is resolve_model_spec(
        mistral_runtime, "mistral", "deepseek-v4-1-flash-1017"
    )


@pytest.mark.integration
def test_hosted_deepseek_flash_uses_mistral_async_routes(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="deepseek",
        service_provider="mistral",
        model="deepseek-v4-1-flash-1017",
        api_key="mistral-test-key",
    )
    request_calls, stream_calls = [], []

    async def fake_async_request(url, **kwargs):
        request_calls.append((url, kwargs))
        return {
            "id": "deepseek-async",
            "model": "deepseek-v4-1-flash-1017",
            "choices": [{"message": {"content": "Hosted async."}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
        }

    def fake_async_stream_request(url, **kwargs):
        stream_calls.append((url, kwargs))

        async def events():
            yield SSEEvent(
                event=None,
                data={
                    "id": "deepseek-async-stream",
                    "model": "deepseek-v4-1-flash-1017",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Hosted async stream."},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
            yield SSEEvent(
                event=None,
                data={
                    "id": "deepseek-async-stream",
                    "model": "deepseek-v4-1-flash-1017",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 10,
                        "total_tokens": 110,
                        "prompt_tokens_details": {"cached_tokens": 20},
                    },
                },
            )
        return events()


    monkeypatch.setattr(
        mistral_async_client_module, "async_request", fake_async_request
    )
    monkeypatch.setattr(
        mistral_async_client_module,
        "async_stream_request",
        fake_async_stream_request,
    )

    async def run_calls():
        response = await adapter.achat(
            [{"role": "user", "content": "Hello."}]
        )
        completed = []
        streamed = [
            text
            async for text in adapter.astream_chat(
                [{"role": "user", "content": "Hello."}],
                on_done=completed.append,
            )
        ]
        return response, streamed, completed

    response, streamed, completed = asyncio.run(run_calls())
    assert response.response_id == "deepseek-async"
    assert streamed == ["Hosted async stream."]
    assert completed[0].response_id == "deepseek-async-stream"
    _assert_hosted_deepseek_flash_usage_and_cost(response)
    _assert_hosted_deepseek_flash_usage_and_cost(completed[0])
    for url, kwargs in (request_calls[0], stream_calls[0]):
        assert url == "https://api.mistral.ai/v1/responses"
        assert kwargs["headers"]["Authorization"] == "Bearer mistral-test-key"
        assert kwargs["payload"]["model"] == "deepseek-v4-1-flash-1017"
        assert kwargs["payload"]["reasoning"]["effort"] == "none"


@pytest.mark.integration
@pytest.mark.parametrize("reasoning_level", ("none", "low", "high", "max"))
def test_hosted_deepseek_flash_reasoning_values_use_mistral_metadata(
    mistral_runtime: RegistrySpec,
    reasoning_level: str,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="deepseek",
        service_provider="mistral",
        model="deepseek-v4-1-flash-1017",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "choices": [
                {"message": {"content": "Reasoning metadata accepted."}}
            ],
        }
    )
    adapter.adapter._sync_transport = transport

    adapter.chat(
        [{"role": "user", "content": "Continue."}],
        reasoning_level=reasoning_level,
    )

    assert transport.requests[0].payload["reasoning"]["effort"] == reasoning_level
    assert adapter.adapter.model_spec.reasoning_capability.allowed_values == (
        "none", "low", "high", "max"
    )


@pytest.mark.integration
def test_hosted_deepseek_flash_keeps_missing_usage_and_cost_unset(mistral_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="deepseek",
        service_provider="mistral",
        model="deepseek-v4-1-flash-1017",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {"choices": [{"message": {"content": "No usage reported."}}]}
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat([{"role": "user", "content": "Continue."}])

    assert response.usage is None
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.integration
def test_mistral_large_4_registered_pricing_example(mistral_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "id": "cmpl-mistral-large-4-pricing",
            "model": "mistral-large-4",
            "choices": [{"message": {"role": "assistant", "content": "Done"}}],
            "usage": {
                "prompt_tokens": 100_000,
                "completion_tokens": 10_000,
                "total_tokens": 110_000,
                "prompt_tokens_details": {"cached_tokens": 50_000},
            },
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(_mistral_large_4_messages())

    assert response.response_id == "cmpl-mistral-large-4-pricing"
    assert response.content == "Done"
    assert response.usage is not None
    assert response.usage.input_tokens == 100_000
    assert response.usage.output_tokens == 10_000
    assert response.usage.total_tokens == 110_000
    assert response.usage.cached_tokens == 50_000
    assert response.usage.cache_write_tokens is None
    assert response.cost_input == pytest.approx(0.0385)
    assert response.cost_output == pytest.approx(0.0210)
    assert response.cost_total == pytest.approx(0.0595)


@pytest.fixture
def mistral_runtime(monkeypatch):
    model_registry = RegistrySpec()
    assert PLUGIN.model_metadata is not None
    assert model_registry.register_organization_metadata(PLUGIN.model_metadata) is True

    service_provider_registry = ServiceProviderRegistry()
    PLUGIN.register(service_provider_registry)
    monkeypatch.setattr(universal_module, "LLM_REGISTRY", model_registry)
    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        service_provider_registry,
    )
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", model_registry)
    return model_registry


@pytest.mark.integration
def test_direct_zai_only_model_stays_unverified_through_mistral(
    mistral_runtime: RegistrySpec,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = "glm-5.5-direct-only"
    zai_metadata = OrganizationModelMetadata(
        organization="zai",
        organization_data={
            "models": {
                model: {
                    "limits": {
                        "context_window_tokens": 200_000,
                        "max_output_tokens": 20_000,
                    },
                    "pricing_tiers": [
                        {"input_per_1m": 99.0, "output_per_1m": 199.0}
                    ],
                }
            }
        },
    )
    assert mistral_runtime.register_organization_metadata(zai_metadata) is True
    assert resolve_model_spec(mistral_runtime, "zai", model) is not None
    assert resolve_model_spec(mistral_runtime, "mistral", model) is None

    caplog.set_level(logging.WARNING)
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        adapter = UniversalLLMAPIAdapter(
            organization="zai",
            service_provider="mistral",
            model=model,
            api_key="mistral-test-key",
        )
        transport = FakeSyncTransport(
            {
                "model": model,
                "choices": [{"message": {"content": "Unverified."}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }
        )
        adapter.adapter._sync_transport = transport
        response = adapter.chat([{"role": "user", "content": "Test routing."}])

    assert adapter.organization == "zai"
    assert adapter.service_provider == "mistral"
    assert adapter.model == model
    assert adapter.adapter.service_provider == "mistral"
    assert adapter.adapter.model == model
    assert adapter.adapter.model_spec is None
    assert any(
        "not verified" in str(item.message) and model in str(item.message)
        for item in caught_warnings
    )
    assert any(
        record.levelno >= logging.WARNING
        and f"Unverified model used: {model}" in record.getMessage()
        for record in caplog.records
    )
    assert transport.requests[0].url == "https://api.mistral.ai/v1/responses"
    assert transport.requests[0].headers_dict()["Authorization"] == (
        "Bearer mistral-test-key"
    )
    assert transport.requests[0].payload["model"] == model
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.integration
@pytest.mark.parametrize(
    ("model", "wire_model", "input_rate", "cache_rate", "output_rate"),
    HOSTED_GLM_CASES,
)
@pytest.mark.parametrize(
    ("transport", "transport_class", "streaming"),
    [
        (transport, transport_class, streaming)
        for transport, transport_class in (
            ("requests", RequestsSyncTransport),
            ("httpx", HttpxSyncTransport),
        )
        for streaming in (False, True)
    ],
    ids=["requests-chat", "requests-stream", "httpx-chat", "httpx-stream"],
)
def test_hosted_glm_uses_mistral_sync_route_and_wire_id(
    mistral_runtime: RegistrySpec,
    model: str,
    wire_model: str,
    input_rate: float,
    cache_rate: float,
    output_rate: float,
    transport: str,
    transport_class: type[RequestsSyncTransport] | type[HttpxSyncTransport],
    streaming: bool,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        service_provider="mistral",
        model=model,
        api_key="mistral-test-key",
        transport=transport,
    )
    assert isinstance(adapter.adapter._sync_transport, transport_class)
    fake_transport = FakeSyncTransport(
        {
            "id": "cmpl-hosted-glm-sync",
            "model": wire_model,
            "choices": [{"message": {"content": "Hosted response."}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        },
        events=[
            SSEEvent(
                event=None,
                data={
                    "id": "cmpl-hosted-glm-stream",
                    "model": wire_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Hosted stream."},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        ],
    )
    adapter.adapter._sync_transport = fake_transport

    if streaming:
        completed = []
        assert list(
            adapter.stream_chat(
                [{"role": "user", "content": "Say hello."}],
                on_done=completed.append,
            )
        ) == ["Hosted stream."]
        request = fake_transport.stream_requests[0]
        assert completed[0].response_id == "cmpl-hosted-glm-stream"
    else:
        response = adapter.chat([{"role": "user", "content": "Say hello."}])
        request = fake_transport.requests[0]
        assert response.response_id == "cmpl-hosted-glm-sync"
        assert response.content == "Hosted response."

    assert adapter.organization == "zai"
    assert adapter.service_provider == "mistral"
    assert adapter.model == model
    assert adapter.adapter.service_provider == "mistral"
    assert adapter.adapter.model == model
    assert request.url == "https://api.mistral.ai/v1/responses"
    assert request.headers_dict()["Authorization"] == "Bearer mistral-test-key"
    assert request.payload["model"] == wire_model
    _assert_hosted_glm_profile(
        adapter,
        mistral_runtime,
        model,
        wire_model,
        input_rate,
        cache_rate,
        output_rate,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("model", "wire_model", "input_rate", "cache_rate", "output_rate"),
    HOSTED_GLM_CASES,
)
def test_hosted_glm_uses_mistral_async_routes_and_wire_id(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    wire_model: str,
    input_rate: float,
    cache_rate: float,
    output_rate: float,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        service_provider="mistral",
        model=model,
        api_key="mistral-test-key",
    )
    request_calls = []
    stream_calls = []

    async def fake_async_request(url, **kwargs):
        request_calls.append((url, kwargs))
        return {
            "id": "cmpl-hosted-glm-async",
            "model": wire_model,
            "choices": [{"message": {"content": "Hosted async response."}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }

    def fake_async_stream_request(url, **kwargs):
        stream_calls.append((url, kwargs))

        async def events():
            yield SSEEvent(
                event=None,
                data={
                    "id": "cmpl-hosted-glm-async-stream",
                    "model": wire_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Hosted async stream."},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        return events()

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )
    monkeypatch.setattr(
        mistral_async_client_module,
        "async_stream_request",
        fake_async_stream_request,
    )

    async def run_calls():
        response = await adapter.achat(
            [{"role": "user", "content": "Say hello."}]
        )
        completed = []
        streamed = [
            text
            async for text in adapter.astream_chat(
                [{"role": "user", "content": "Say hello."}],
                on_done=completed.append,
            )
        ]
        return response, streamed, completed

    response, streamed, completed = asyncio.run(run_calls())

    assert response.response_id == "cmpl-hosted-glm-async"
    assert response.content == "Hosted async response."
    assert streamed == ["Hosted async stream."]
    assert completed[0].response_id == "cmpl-hosted-glm-async-stream"
    assert adapter.organization == "zai"
    assert adapter.service_provider == "mistral"
    assert adapter.model == model
    assert adapter.adapter.service_provider == "mistral"
    assert adapter.adapter.model == model
    for url, kwargs in (request_calls[0], stream_calls[0]):
        assert url == "https://api.mistral.ai/v1/responses"
        assert kwargs["headers"]["Authorization"] == "Bearer mistral-test-key"
        assert kwargs["payload"]["model"] == wire_model
    _assert_hosted_glm_profile(
        adapter,
        mistral_runtime,
        model,
        wire_model,
        input_rate,
        cache_rate,
        output_rate,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("transport", "transport_class"),
    [
        ("requests", RequestsSyncTransport),
        ("httpx", HttpxSyncTransport),
    ],
)
def test_mistral_large_4_sync_chat_recognition_and_transport(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    transport: str,
    transport_class: type[RequestsSyncTransport] | type[HttpxSyncTransport],
) -> None:
    caplog.set_level(logging.WARNING)
    response_payload = {
        "id": "cmpl-mistral-large-4-sync",
        "model": "mistral-large-4",
        "choices": [{"message": {"role": "assistant", "content": "Done"}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11},
    }
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        adapter = UniversalLLMAPIAdapter(
            organization="mistral",
            model="mistral-large-4",
            api_key="mistral-test-key",
            transport=transport,
        )
        assert isinstance(adapter.adapter._sync_transport, transport_class)
        fake_transport = FakeSyncTransport(response_payload)
        adapter.adapter._sync_transport = fake_transport

        response = adapter.chat(_mistral_large_4_messages())

    assert response.response_id == "cmpl-mistral-large-4-sync"
    assert response.usage is not None
    assert response.usage.total_tokens == 11
    request = fake_transport.requests[0]
    assert request.payload["model"] == "mistral-large-4-0"
    assert request.payload["input"] == _mistral_large_4_expected_messages()
    _assert_mistral_large_4_recognized(adapter, caught_warnings, caplog)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("request_kwargs", "public_reasoning_level"),
    [
        ({}, None),
        ({"reasoning_level": "none"}, "none"),
        ({"reasoning_level": "low"}, "low"),
        ({"reasoning_level": "medium"}, "medium"),
        ({"reasoning_level": "high"}, "high"),
        ({"reasoning_level": "minimal"}, "minimal"),
        ({"reasoning_level": 1234}, 1234),
    ],
    ids=["omitted", "none", "low", "medium", "high", "other-string", "integer"],
)
def test_mistral_large_4_sync_async_reasoning_effort_matches_shared_resolver(
    mistral_runtime,
    monkeypatch,
    caplog,
    request_kwargs,
    public_reasoning_level,
):
    caplog.set_level(logging.WARNING)
    response_payload = {
        "id": "cmpl-mistral-large-4-reasoning",
        "model": "mistral-large-4",
        "choices": [{"message": {"role": "assistant", "content": "Done"}}],
    }
    sync_transport = FakeSyncTransport(response_payload)
    async_calls = []

    async def fake_async_request(url, **kwargs):
        async_calls.append((url, kwargs))
        return response_payload

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )

    sync_adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    sync_adapter.adapter._sync_transport = sync_transport
    if public_reasoning_level is None:
        expected_effort = "low"
        expected_warnings = []
    else:
        expected = resolve_reasoning_level(
            sync_adapter.adapter.model_spec,
            public_reasoning_level,
        )
        expected_effort = expected.provider_value
        expected_warnings = [expected.warning] if expected.warning else []

    with warnings.catch_warnings(record=True) as sync_warnings:
        warnings.simplefilter("always")
        sync_adapter.chat(_mistral_large_4_messages(), **request_kwargs)

    async_adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    with warnings.catch_warnings(record=True) as async_warnings:
        warnings.simplefilter("always")
        asyncio.run(
            async_adapter.achat(_mistral_large_4_messages(), **request_kwargs)
        )

    assert [str(item.message) for item in sync_warnings] == expected_warnings
    assert [str(item.message) for item in async_warnings] == expected_warnings
    _assert_large_4_reasoning_payload_parity(
        sync_transport,
        async_calls,
        expected_effort,
    )
    assert sync_adapter.adapter.model_spec is not None
    assert sync_adapter.adapter.model_spec.name == "mistral-large-4"
    assert async_adapter.adapter.model_spec is not None
    assert async_adapter.adapter.model_spec.name == "mistral-large-4"
    assert not any(
        record.levelno >= logging.WARNING
        and "Unverified model used: mistral-large-4" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.integration
def test_mistral_large_4_sync_async_capture_reasoning_alone_defaults_effort_silently(
    mistral_runtime,
    monkeypatch,
):
    response_payload = {
        "id": "cmpl-mistral-large-4-capture",
        "model": "mistral-large-4",
        "choices": [{"message": {"role": "assistant", "content": "Done"}}],
    }
    sync_transport = FakeSyncTransport(response_payload)
    async_calls = []

    async def fake_async_request(url, **kwargs):
        async_calls.append((url, kwargs))
        return response_payload

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )

    sync_adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    sync_adapter.adapter._sync_transport = sync_transport
    async_adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )

    with warnings.catch_warnings(record=True) as sync_warnings:
        warnings.simplefilter("always")
        sync_adapter.chat(
            _mistral_large_4_messages(),
            capture_reasoning=True,
        )
    with warnings.catch_warnings(record=True) as async_warnings:
        warnings.simplefilter("always")
        asyncio.run(
            async_adapter.achat(
                _mistral_large_4_messages(),
                capture_reasoning=True,
            )
        )

    assert not sync_warnings
    assert not async_warnings
    _assert_large_4_reasoning_payload_parity(sync_transport, async_calls, "low")


@pytest.mark.integration
@pytest.mark.parametrize("api_kind", ["sync", "async"])
@pytest.mark.parametrize("capture_reasoning", [False, True])
@pytest.mark.parametrize(
    ("content", "expected_visible", "expected_reasoning"),
    [
        ("Plain string answer", "Plain string answer", []),
        (
            [
                {
                    "type": "thinking",
                    "thinking": [
                        {"type": "text", "text": "First thought."},
                        {"type": "text", "text": "Second thought."},
                    ],
                },
                {"type": "text", "text": "Visible answer."},
            ],
            "Visible answer.",
            ["First thought.", "Second thought."],
        ),
        (
            [
                {
                    "type": "thinking",
                    "thinking": [{"type": "text", "text": "Only thought."}],
                }
            ],
            None,
            ["Only thought."],
        ),
        ([], None, []),
        (None, None, []),
    ],
    ids=["plain-string", "mixed", "thinking-only", "empty", "absent-reasoning"],
)
def test_mistral_large_4_chat_captures_provider_reasoning_separately(
    mistral_runtime,
    monkeypatch,
    api_kind,
    capture_reasoning,
    content,
    expected_visible,
    expected_reasoning,
):
    response_payload = {
        "id": "cmpl-mistral-large-4-chat-reasoning",
        "model": "mistral-large-4",
        "choices": [{"message": {"content": content}}],
    }
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    if api_kind == "sync":
        adapter.adapter._sync_transport = FakeSyncTransport(response_payload)
        response = adapter.chat(
            _mistral_large_4_messages(),
            capture_reasoning=capture_reasoning,
        )
    else:
        async def fake_async_request(url, **kwargs):
            return response_payload

        monkeypatch.setattr(
            mistral_async_client_module,
            "async_request",
            fake_async_request,
        )
        response = asyncio.run(
            adapter.achat(
                _mistral_large_4_messages(),
                capture_reasoning=capture_reasoning,
            )
        )

    assert response.content == expected_visible
    expected_events = expected_reasoning if capture_reasoning else []
    assert [event.text for event in response.reasoning_events] == expected_events
    if response.content is not None:
        assert all(text not in response.content for text in expected_reasoning)


def _mistral_large_4_reasoning_stream_events():
    return [
        SSEEvent(
            event=None,
            data={
                "id": "cmpl-mistral-large-4-reasoning-stream",
                "model": "mistral-large-4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": [
                                        {"type": "text", "text": "Plan "},
                                        {"type": "text", "text": "carefully."},
                                    ],
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
        ),
        SSEEvent(
            event=None,
            data={
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": [
                                        {"type": "text", "text": "Closing thought."}
                                    ],
                                },
                                {"type": "text", "text": "Hello"},
                                {"type": "text", "text": " world"},
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            },
        ),
        SSEEvent(
            event=None,
            data={
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "!"},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
    ]


@pytest.mark.integration
@pytest.mark.parametrize("api_kind", ["sync", "async"])
@pytest.mark.parametrize("capture_reasoning", [False, True])
def test_mistral_large_4_stream_keeps_reasoning_out_of_visible_text(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    api_kind: str,
    capture_reasoning: bool,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    async_stream_request = {}
    if api_kind == "sync":
        adapter.adapter._sync_transport = FakeSyncTransport(
            {}, events=_mistral_large_4_reasoning_stream_events()
        )
    else:
        def fake_async_stream_request(url, **kwargs):
            async_stream_request.update(kwargs)

            async def events():
                for event in _mistral_large_4_reasoning_stream_events():
                    yield event

            return events()

        monkeypatch.setattr(
            mistral_async_client_module,
            "async_stream_request",
            fake_async_stream_request,
        )

    deltas = []
    chunks = []
    reasoning = []
    completed = []
    if api_kind == "sync":
        streamed = list(
            adapter.stream_chat(
                _mistral_large_4_messages(),
                capture_reasoning=capture_reasoning,
                buffer_chars=100,
                on_delta=deltas.append,
                on_chunk=chunks.append,
                on_reasoning=reasoning.append,
                on_done=completed.append,
            )
        )
    else:
        async def collect_stream():
            async def on_delta(text):
                deltas.append(text)

            async def on_chunk(chunk):
                chunks.append(chunk)

            async def on_reasoning(event):
                reasoning.append(event)

            async def on_done(response):
                completed.append(response)

            return [
                text
                async for text in adapter.astream_chat(
                    _mistral_large_4_messages(),
                    capture_reasoning=capture_reasoning,
                    buffer_chars=100,
                    on_delta=on_delta,
                    on_chunk=on_chunk,
                    on_reasoning=on_reasoning,
                    on_done=on_done,
                )
            ]

        streamed = asyncio.run(collect_stream())

    expected_reasoning = (
        ["Plan ", "carefully.", "Closing thought."]
        if capture_reasoning
        else []
    )
    assert "".join(streamed) == "Hello world!"
    assert "".join(deltas) == "Hello world!"
    assert "".join(chunk.text for chunk in chunks) == "Hello world!"
    assert [event.text for event in reasoning] == expected_reasoning
    assert len(completed) == 1
    assert completed[0].content == "Hello world!"
    assert [event.text for event in completed[0].reasoning_events] == (
        expected_reasoning
    )
    if api_kind == "sync":
        assert adapter.adapter._sync_transport.stream_requests[0].payload[
            "reasoning"
        ]["effort"] == "low"
    else:
        assert async_stream_request["payload"]["reasoning"]["effort"] == "low"
    for visible_fragments in (streamed, deltas, [chunk.text for chunk in chunks]):
        assert all(
            reasoning_text not in fragment
            for reasoning_text in expected_reasoning
            for fragment in visible_fragments
        )


@pytest.mark.integration
@pytest.mark.parametrize("api_kind", ["sync", "async"])
@pytest.mark.parametrize("capture_reasoning", [False, True])
def test_mistral_large_4_text_only_stream_does_not_synthesize_reasoning(
    mistral_runtime,
    monkeypatch,
    api_kind,
    capture_reasoning,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    event = SSEEvent(
        event=None,
        data={
            "id": "cmpl-mistral-large-4-text-only-stream",
            "model": "mistral-large-4",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Visible answer only."},
                    "finish_reason": "stop",
                }
            ],
        },
    )
    if api_kind == "sync":
        adapter.adapter._sync_transport = FakeSyncTransport({}, events=[event])
    else:
        def fake_async_stream_request(url, **kwargs):
            async def events():
                yield event

            return events()

        monkeypatch.setattr(
            mistral_async_client_module,
            "async_stream_request",
            fake_async_stream_request,
        )

    reasoning = []
    completed = []
    if api_kind == "sync":
        streamed = list(
            adapter.stream_chat(
                _mistral_large_4_messages(),
                capture_reasoning=capture_reasoning,
                on_reasoning=reasoning.append,
                on_done=completed.append,
            )
        )
    else:
        async def collect_stream():
            async def on_reasoning(reasoning_event):
                reasoning.append(reasoning_event)

            async def on_done(response):
                completed.append(response)

            return [
                text
                async for text in adapter.astream_chat(
                    _mistral_large_4_messages(),
                    capture_reasoning=capture_reasoning,
                    on_reasoning=on_reasoning,
                    on_done=on_done,
                )
            ]

        streamed = asyncio.run(collect_stream())

    assert "".join(streamed) == "Visible answer only."
    assert reasoning == []
    assert len(completed) == 1
    assert completed[0].content == "Visible answer only."
    assert completed[0].reasoning_events == []


@pytest.mark.integration
def test_mistral_large_4_sync_stream_preserves_response_metadata(
    mistral_runtime: RegistrySpec,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    stream_event = SSEEvent(
        event=None,
        data={
            "id": "cmpl-mistral-large-4-sync-stream",
            "model": "mistral-large-4",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Streamed"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
        },
    )
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        adapter = UniversalLLMAPIAdapter(
            organization="mistral",
            model="mistral-large-4",
            api_key="mistral-test-key",
        )
        fake_transport = FakeSyncTransport({}, events=[stream_event])
        adapter.adapter._sync_transport = fake_transport
        completed = []
        streamed = list(
            adapter.stream_chat(
                _mistral_large_4_messages(),
                on_done=completed.append,
            )
        )

    assert streamed == ["Streamed"]
    assert len(completed) == 1
    assert completed[0].response_id == "cmpl-mistral-large-4-sync-stream"
    assert completed[0].usage is not None
    assert completed[0].usage.total_tokens == 8
    payload = fake_transport.stream_requests[0].payload
    assert payload["model"] == "mistral-large-4-0"
    assert payload["input"] == _mistral_large_4_expected_messages()
    _assert_mistral_large_4_recognized(adapter, caught_warnings, caplog)


@pytest.mark.integration
def test_mistral_large_4_async_chat_and_stream_preserve_request_and_response(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    request_calls = []
    stream_calls = []

    async def fake_async_request(url, **kwargs):
        request_calls.append((url, kwargs))
        return {
            "id": "cmpl-mistral-large-4-async",
            "model": "mistral-large-4",
            "choices": [{"message": {"role": "assistant", "content": "Async done"}}],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 3,
                "total_tokens": 12,
            },
        }

    def fake_async_stream_request(url, **kwargs):
        stream_calls.append((url, kwargs))

        async def events():
            yield SSEEvent(
                event=None,
                data={
                    "id": "cmpl-mistral-large-4-async-stream",
                    "model": "mistral-large-4",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Async streamed"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 5,
                        "total_tokens": 13,
                    },
                },
            )

        return events()

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )
    monkeypatch.setattr(
        mistral_async_client_module,
        "async_stream_request",
        fake_async_stream_request,
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        adapter = UniversalLLMAPIAdapter(
            organization="mistral",
            model="mistral-large-4",
            api_key="mistral-test-key",
        )

        async def run_calls():
            response = await adapter.achat(_mistral_large_4_messages())
            completed = []
            streamed = [
                text
                async for text in adapter.astream_chat(
                    _mistral_large_4_messages(),
                    on_done=completed.append,
                )
            ]
            return response, streamed, completed

        response, streamed, completed = asyncio.run(run_calls())

    assert response.response_id == "cmpl-mistral-large-4-async"
    assert response.usage is not None
    assert response.usage.total_tokens == 12
    assert streamed == ["Async streamed"]
    assert len(completed) == 1
    assert completed[0].response_id == "cmpl-mistral-large-4-async-stream"
    assert completed[0].usage is not None
    assert completed[0].usage.total_tokens == 13
    assert request_calls[0][1]["payload"]["model"] == "mistral-large-4-0"
    assert request_calls[0][1]["payload"]["input"] == (
        _mistral_large_4_expected_messages()
    )
    assert stream_calls[0][1]["payload"]["model"] == "mistral-large-4-0"
    assert stream_calls[0][1]["payload"]["input"] == (
        _mistral_large_4_expected_messages()
    )
    _assert_mistral_large_4_recognized(adapter, caught_warnings, caplog)


@pytest.mark.integration
def test_mistral_large_4_tool_result_history_is_sent_without_tool_execution(
    mistral_runtime: RegistrySpec,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    tool = ToolSpec(
        name="get_weather",
        description="Get weather",
        json_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )
    transport = FakeSyncTransport(
        {
            "model": "mistral-large-4",
            "choices": [{"message": {"content": "It is sunny."}}],
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_weather_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"Paris"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_weather_1",
                "content": '{"temperature_c":21}',
            },
        ],
        tools=[tool],
        tool_choice="auto",
    )

    assert response.content == "It is sunny."
    payload = transport.requests[0].payload
    assert payload["model"] == "mistral-large-4-0"
    assert payload["input"][2] == {
        "type": "function_call_output",
        "call_id": "call_weather_1",
        "output": '{"temperature_c":21}',
    }
    assert len(transport.requests) == 1


@pytest.mark.integration
def test_mistral_large_4_normalizes_provider_tool_calls(mistral_runtime: RegistrySpec) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    tool = ToolSpec(name="get_weather", json_schema={"type": "object"})
    transport = FakeSyncTransport(
        {
            "model": "mistral-large-4",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_large_4",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Paris"}',
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [{"role": "user", "content": "Weather in Paris?"}],
        tools=[tool],
        tool_choice="any",
    )

    assert response.tool_calls is not None
    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "Paris"}
    assert response.tool_calls[0].call_id == "call_large_4"
    assert transport.requests[0].payload["model"] == "mistral-large-4-0"
    assert transport.requests[0].payload["tool_choice"] == "required"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool_choice", "expected_payload"),
    [
        ("none", "none"),
        (
            "get_weather",
            {"type": "function", "name": "get_weather"},
        ),
    ],
)
def test_mistral_large_4_accepts_none_and_valid_named_tool_choices(
    mistral_runtime: RegistrySpec, tool_choice: object, expected_payload: dict[str, object]
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    tool = ToolSpec(name="get_weather", json_schema={"type": "object"})
    transport = FakeSyncTransport(
        {
            "model": "mistral-large-4",
            "choices": [{"message": {"content": "Done."}}],
        }
    )
    adapter.adapter._sync_transport = transport

    adapter.chat(
        [{"role": "user", "content": "Weather?"}],
        tools=[tool],
        tool_choice=tool_choice,
    )

    assert transport.requests[0].payload["model"] == "mistral-large-4-0"
    assert transport.requests[0].payload["tool_choice"] == expected_payload


@pytest.mark.integration
def test_mistral_large_4_rejects_unknown_named_tool_before_transport(mistral_runtime):
    from llm_api_adapter.errors.llm_api_error import ToolChoiceError

    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport({})
    adapter.adapter._sync_transport = transport

    with pytest.raises(ToolChoiceError):
        adapter.chat(
            [{"role": "user", "content": "Weather?"}],
            tools=[ToolSpec(name="get_weather", json_schema={"type": "object"})],
            tool_choice="missing_tool",
        )

    assert transport.requests == []


@pytest.mark.integration
def test_mistral_large_4_structured_output_schema_and_response_model(mistral_runtime: RegistrySpec) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-large-4",
                "choices": [{"message": {"content": '{"answer":"ok"}'}}],
            },
            {
                "model": "mistral-large-4",
                "choices": [
                    {"message": {"content": NESTED_PYDANTIC_RESPONSE_JSON}}
                ],
            },
        ],
    )
    adapter.adapter._sync_transport = transport

    schema_response = adapter.chat(
        [{"role": "user", "content": "Answer as JSON."}],
        json_schema=FLAT_OBJECT_SCHEMA,
    )
    model_response = adapter.chat(
        [{"role": "user", "content": "Return contact."}],
        response_model=NestedPydanticResponse,
    )

    assert schema_response.parsed_json == {"answer": "ok"}
    assert model_response.parsed_json == {"contact": {"name": "Ada"}}
    assert model_response.parsed_model == NestedPydanticResponse(
        contact={"name": "Ada"}
    )
    for request in transport.requests:
        assert request.payload["model"] == "mistral-large-4-0"
        assert request.payload["text"]["format"]["type"] == "json_schema"
    assert transport.requests[0].payload["text"]["format"]["schema"] == FLAT_OBJECT_SCHEMA


@pytest.mark.integration
def test_mistral_large_4_structured_preflight_and_terminal_errors(mistral_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    preflight_transport = FakeSyncTransport({})
    adapter.adapter._sync_transport = preflight_transport
    with pytest.raises(JSONSchemaError):
        adapter.chat(
            [{"role": "user", "content": "Invalid schema."}],
            json_schema={"type": "object", "required": ["missing"]},
        )
    assert preflight_transport.requests == []

    for payload, kwargs in [
        (
            {"model": "mistral-large-4", "choices": [{"message": {"content": "{"}}]},
            {"json_schema": FLAT_OBJECT_SCHEMA},
        ),
        (
            {
                "model": "mistral-large-4",
                "choices": [{"message": {"content": '{"contact":{}}'}}],
            },
            {"response_model": NestedPydanticResponse},
        ),
    ]:
        transport = FakeSyncTransport(payload)
        adapter.adapter._sync_transport = transport
        with pytest.raises(JSONSchemaError):
            adapter.chat([{"role": "user", "content": "Structured."}], **kwargs)
        assert len(transport.requests) == 1
        assert transport.requests[0].payload["model"] == "mistral-large-4-0"


@pytest.mark.integration
def test_mistral_large_4_incomplete_response_has_no_parsed_result(mistral_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "model": "mistral-large-4",
            "choices": [{"finish_reason": "length", "message": {"content": None}}],
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [{"role": "user", "content": "Structured."}],
        response_model=NestedPydanticResponse,
    )

    assert response.incomplete_reason == "length"
    assert response.parsed_json is None
    assert response.parsed_model is None
    assert transport.requests[0].payload["model"] == "mistral-large-4-0"


@pytest.mark.integration
def test_mistral_large_4_images_and_pdf_documents_use_existing_adaptations(
    mistral_runtime: RegistrySpec,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-large-4",
                "choices": [{"message": {"content": "Image ok"}}],
            },
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# One"}, {"markdown": "# Two"}],
                "usage_info": {"pages_processed": 2},
            },
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Three"}],
                "usage_info": {"pages_processed": 1},
            },
            {
                "model": "mistral-large-4",
                "choices": [{"message": {"content": "PDF ok"}}],
            },
        ],
    )
    adapter.adapter._sync_transport = transport

    image_response = adapter.chat(
        [
            UserMessage(
                "Describe these.",
                files=[
                    ImagePart(data=b"png", media_type="image/png"),
                    ImagePart(url="https://example.com/image.jpg"),
                ],
            )
        ]
    )
    pdf_response = adapter.chat(
        [
            UserMessage(
                "Summarize PDFs.",
                files=[
                    DocumentPart(data=b"%PDF", media_type="application/pdf"),
                    DocumentPart(url="https://example.com/file.pdf"),
                ],
            )
        ]
    )

    assert image_response.content == "Image ok"
    assert transport.requests[0].payload["model"] == "mistral-large-4-0"
    assert transport.requests[0].payload["input"][0]["content"][1:] == [
        {"type": "input_image", "image_url": "data:image/png;base64,cG5n", "detail": "auto"},
        {"type": "input_image", "image_url": "https://example.com/image.jpg", "detail": "auto"},
    ]
    assert pdf_response.content == "PDF ok"
    assert [request.url for request in transport.requests[1:]] == [
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/responses",
    ]
    assert [request.payload["model"] for request in transport.requests[1:]] == [
        "mistral-ocr-4-1",
        "mistral-ocr-4-1",
        "mistral-large-4-0",
    ]
    assert transport.requests[1].payload["document"]["document_url"] == (
        "data:application/pdf;base64,JVBERg=="
    )
    assert transport.requests[2].payload["document"]["document_url"] == (
        "https://example.com/file.pdf"
    )
    assert transport.requests[3].payload["input"] == [{
        "role": "user",
        "content": (
            "Summarize PDFs.\n\n"
            "<document index=\"1\">\n# One\n\n---\n\n# Two\n</document>\n\n"
            "<document index=\"2\">\n# Three\n</document>"
        ),
    }]


@pytest.mark.integration
def test_mistral_large_4_authorization_rejection_does_not_substitute_model(
    mistral_runtime,
):
    from types import SimpleNamespace

    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )

    class RejectingTransport(FakeSyncTransport):
        def post_json(self, request, *, http_error_handler=None):
            self.requests.append(request)
            error = RuntimeError("model access denied")
            error.response = SimpleNamespace(
                status_code=403,
                json=lambda: {
                    "error": {
                        "type": "authorization_error",
                        "message": "model access denied",
                    }
                },
            )
            http_error_handler(error)
            raise AssertionError("authorization handler should raise")

    transport = RejectingTransport({})
    adapter.adapter._sync_transport = transport

    with pytest.raises(LLMAPIAuthorizationError):
        adapter.chat([{"role": "user", "content": "Test model access."}])

    assert len(transport.requests) == 1
    assert transport.requests[0].payload["model"] == "mistral-large-4-0"


@pytest.mark.integration
@pytest.mark.parametrize("end_mode", ["failure", "close"])
def test_mistral_large_4_sync_stream_failure_and_close_skip_done_and_cleanup(
    mistral_runtime, end_mode
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    closed = []

    class CloseableStreamTransport:
        def __init__(self):
            self.stream_requests = []

        def post_sse(
            self,
            request,
            *,
            http_error_handler=None,
            stream_error_handler=None,
        ):
            self.stream_requests.append(request)

            def events():
                try:
                    yield SSEEvent(
                        event=None,
                        data={
                            "model": "mistral-large-4",
                            "choices": [
                                {"index": 0, "delta": {"content": "part"}}
                            ],
                        },
                    )
                    if end_mode == "failure":
                        raise LLMAPIClientError(detail="stream failed")
                    yield SSEEvent(
                        event=None,
                        data={
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": "later"},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                    )
                finally:
                    closed.append(True)

            return events()

    transport = CloseableStreamTransport()
    adapter.adapter._sync_transport = transport
    completed = []
    stream = adapter.stream_chat(
        [{"role": "user", "content": "Stream."}],
        on_done=completed.append,
    )

    if end_mode == "failure":
        with pytest.raises(LLMAPIClientError):
            list(stream)
    else:
        assert next(stream) == "part"
        stream.close()

    assert completed == []
    assert closed == [True]
    assert transport.stream_requests[0].payload["model"] == "mistral-large-4-0"


@pytest.mark.integration
def test_mistral_large_4_async_stream_cancellation_skips_done_and_closes(
    mistral_runtime, monkeypatch
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    stream_calls = []
    closed = []

    def fake_async_stream_request(url, **kwargs):
        stream_calls.append((url, kwargs))

        async def events():
            try:
                yield SSEEvent(
                    event=None,
                    data={
                        "model": "mistral-large-4",
                        "choices": [
                            {"index": 0, "delta": {"content": "first"}}
                        ],
                    },
                )
                await asyncio.Event().wait()
            finally:
                closed.append(True)

        return events()

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_stream_request",
        fake_async_stream_request,
    )

    async def run_cancelled_stream():
        completed = []
        stream = adapter.astream_chat(
            [{"role": "user", "content": "Stream."}],
            on_done=completed.append,
        )
        with pytest.raises(asyncio.CancelledError):
            async for text in stream:
                raise asyncio.CancelledError
        return completed

    completed = asyncio.run(run_cancelled_stream())

    assert completed == []
    assert closed == [True]
    assert stream_calls[0][1]["payload"]["model"] == "mistral-large-4-0"


@pytest.mark.integration
def test_plugin_registers_verified_models_and_universal_adapter(mistral_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-small-2603",
        api_key="mistral-test-key",
    )

    assert isinstance(adapter.adapter, MistralAdapter)
    assert adapter.adapter.service_provider == "mistral"
    assert resolve_model_spec(
        mistral_runtime,
        "mistral",
        "mistral-small-2603",
    ) is adapter.adapter.model_spec
    assert resolve_model_spec(
        mistral_runtime,
        "mistral",
        "mistral-large-2512",
    ) is not None
    meter = resolve_metered_operation_spec(mistral_runtime, "mistral", "ocr")
    assert meter is not None
    assert (meter.model, meter.unit, meter.rate, meter.currency) == (
        "mistral-ocr-4-1",
        "page",
        0.004,
        "USD",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "reasoning_values", "rates_per_million"),
    [
        ("mistral-small-2603", ("none", "high"), (0.15, 0.015, 0.6)),
        ("mistral-medium-3-5", ("none", "high"), (1.5, 0.15, 7.5)),
        ("mistral-large-2512", None, (0.5, 0.05, 1.5)),
    ],
    ids=["small-2603", "medium-3-5", "large-2512"],
)
def test_existing_mistral_models_retain_baseline_profile(
    mistral_runtime,
    model,
    reasoning_values,
    rates_per_million,
):
    model_spec = resolve_model_spec(mistral_runtime, "mistral", model)

    assert model_spec is not None
    assert model_spec.name == model
    assert model_spec.limits.context_window_tokens == 256_000
    assert model_spec.limits.max_output_tokens == 256_000
    assert model_spec.pricing_tiers.currency == "USD"
    assert len(model_spec.pricing_tiers.tiers) == 1
    tier = model_spec.pricing_tiers.tiers[0]
    assert tier.in_per_token == pytest.approx(rates_per_million[0] / 1_000_000)
    assert tier.cache_read_in_per_token == pytest.approx(
        rates_per_million[1] / 1_000_000
    )
    assert tier.out_per_token == pytest.approx(rates_per_million[2] / 1_000_000)

    if reasoning_values is None:
        assert model_spec.reasoning_capability is None
        assert resolve_reasoning_level(model_spec, "high").provider_value is None
        assert any(
            item.capability_id == "reasoning_control"
            and item.behavior_id == "ignored"
            for item in model_spec.require_capability_profile()
        )
    else:
        assert model_spec.reasoning_capability is not None
        assert model_spec.reasoning_capability.allowed_values == reasoning_values
        assert resolve_reasoning_level(model_spec, "none").provider_value == "none"
        assert resolve_reasoning_level(model_spec, "high").provider_value == "high"

    exceptions = {
        item.capability_id: item.behavior_id
        for item in model_spec.require_capability_profile()
    }
    assert exceptions["pdf_url"] == "pass"
    assert exceptions["pdf_bytes"] == "pass"
    assert exceptions["provider_continuation"] == "ignored"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("model", "rates_per_million"),
    [
        ("mistral-small-2603", (0.15, 0.015, 0.6)),
        ("mistral-medium-3-5", (1.5, 0.15, 7.5)),
        ("mistral-large-2512", (0.5, 0.05, 1.5)),
    ],
    ids=["small-2603", "medium-3-5", "large-2512"],
)
def test_existing_mistral_models_preserve_history_pdf_and_continuation_behavior(
    mistral_runtime: RegistrySpec,
    caplog: pytest.LogCaptureFixture,
    model: str,
    rates_per_million: tuple[float, float, float],
) -> None:
    caplog.set_level(logging.WARNING)
    history = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_weather_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_weather_1",
            "content": '{"temperature_c":21}',
        },
    ]
    transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": model,
                "choices": [{"message": {"content": "It is sunny."}}],
            },
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Bytes PDF"}],
                "usage_info": {"pages_processed": 1},
            },
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# URL PDF"}],
                "usage_info": {"pages_processed": 1},
            },
            {
                "model": model,
                "choices": [{"message": {"content": "PDF summary."}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ],
    )
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        adapter = UniversalLLMAPIAdapter(
            organization="mistral",
            model=model,
            api_key="mistral-test-key",
        )
        adapter.adapter._sync_transport = transport
        history_response = adapter.chat(
            history,
            previous_response=ChatResponse(response_id="cmpl-previous"),
            reasoning_level="high",
        )
    pdf_response = adapter.chat(
        [
            UserMessage(
                "Summarize PDFs.",
                files=[
                    DocumentPart(data=b"%PDF", media_type="application/pdf"),
                    DocumentPart(url="https://example.com/file.pdf"),
                ],
            )
        ]
    )

    assert history_response.content == "It is sunny."
    history_payload = transport.requests[0].payload
    assert history_payload["model"] == model
    assert "instructions" not in history_payload
    assert history_payload["input"][0] == {
        "role": "user", "content": "Weather in Paris?"
    }
    assert len(history_payload["input"]) == 3
    assert history_payload["input"][1]["type"] == "function_call"
    assert history_payload["input"][1]["call_id"] == "call_weather_1"
    assert history_payload["input"][1]["name"] == "get_weather"
    assert json.loads(history_payload["input"][1]["arguments"]) == {"city": "Paris"}
    assert history_payload["input"][2] == {
        "type": "function_call_output", "call_id": "call_weather_1",
        "output": '{"temperature_c":21}',
    }
    _assert_no_continuation_fields(history_payload, "cmpl-previous")
    if model == "mistral-large-2512":
        assert "reasoning" not in history_payload
        assert any(
            "does not support reasoning" in str(item.message)
            for item in caught_warnings
        )
    else:
        assert history_payload["reasoning"]["effort"] == "high"
        assert not any(
            "reasoning" in str(item.message).lower()
            for item in caught_warnings
        )
    assert not any(
        "not verified" in str(item.message) and model in str(item.message)
        for item in caught_warnings
    )
    assert not any(
        record.levelno >= logging.WARNING
        and f"Unverified model used: {model}" in record.getMessage()
        for record in caplog.records
    )
    assert pdf_response.content == "PDF summary."
    assert [request.url for request in transport.requests[1:]] == [
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/responses",
    ]
    assert [
        transport.requests[index].payload["document"]["document_url"]
        for index in (1, 2)
    ] == [
        "data:application/pdf;base64,JVBERg==",
        "https://example.com/file.pdf",
    ]
    final_pdf_payload = transport.requests[3].payload
    assert final_pdf_payload["model"] == model
    assert final_pdf_payload["input"] == [{
        "role": "user",
        "content": (
            "Summarize PDFs.\n\n"
            "<document index=\"1\">\n# Bytes PDF\n</document>\n\n"
            "<document index=\"2\">\n# URL PDF\n</document>"
        ),
    }]
    assert pdf_response.cost_input == pytest.approx(
        10 * rates_per_million[0] / 1_000_000
    )
    assert pdf_response.cost_output == pytest.approx(
        2 * rates_per_million[2] / 1_000_000
    )


@pytest.mark.integration
@pytest.mark.parametrize("model", ["mistral-large-4-0", "mistral-large-latest"])
def test_unregistered_mistral_large_4_like_ids_stay_unverified(
    mistral_runtime: RegistrySpec,
    caplog: pytest.LogCaptureFixture,
    model: str,
) -> None:
    caplog.set_level(logging.WARNING)
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model=model,
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "model": model,
            "choices": [{"message": {"content": "Unverified."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
    )
    adapter.adapter._sync_transport = transport

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        response = adapter.chat(
            [{"role": "user", "content": "Test this literal model ID."}],
            reasoning_level="high",
        )

    assert adapter.adapter.model_spec is None
    assert resolve_model_spec(mistral_runtime, "mistral", model) is None
    assert any(
        "not verified" in str(item.message) and model in str(item.message)
        for item in caught_warnings
    )
    assert any(
        record.levelno >= logging.WARNING
        and f"Unverified model used: {model}" in record.getMessage()
        for record in caplog.records
    )
    payload = transport.requests[0].payload
    assert payload["model"] == model
    assert "reasoning" not in payload
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.integration
def test_mistral_large_4_keeps_caller_history_and_does_not_replay_previous_thinking(
    mistral_runtime: RegistrySpec,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    history = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_weather_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_weather_1",
            "content": '{"temperature_c":21}',
        },
    ]
    previous = ChatResponse(
        response_id="cmpl-previous-with-thinking",
        reasoning_events=[
            ReasoningEvent(
                text="Do not replay this private thought.",
                kind="summary",
                index=0,
                elapsed_s=0.0,
                delta_s=0.0,
            )
        ],
        provider_data={
            "thinking": "provider-native thinking from the previous response"
        },
    )
    transport = FakeSyncTransport(
        {
            "id": "cmpl-large-4-history",
            "model": "mistral-large-4",
            "choices": [{"message": {"content": "It is sunny."}}],
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(history, previous_response=previous)

    assert response.content == "It is sunny."
    assert len(transport.requests) == 1
    payload = transport.requests[0].payload
    assert payload["model"] == "mistral-large-4-0"
    assert "instructions" not in payload
    assert payload["input"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "type": "function_call", "call_id": "call_weather_1",
            "name": "get_weather", "arguments": '{"city": "Paris"}',
        },
        {
            "type": "function_call_output", "call_id": "call_weather_1",
            "output": '{"temperature_c":21}',
        },
    ]
    _assert_no_continuation_fields(payload, "cmpl-previous-with-thinking")
    serialized_payload = repr(payload)
    assert "Do not replay this private thought." not in serialized_payload
    assert "provider-native thinking from the previous response" not in serialized_payload


@pytest.mark.integration
def test_universal_chat_builds_direct_mistral_payload_and_finalizes_pricing(
    mistral_runtime: RegistrySpec,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-small-2603",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "id": "cmpl-mistral-1",
            "created": 1_700_000_000,
            "model": "mistral-small-2603",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Bonjour"},
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [
            {"role": "system", "content": "Reply in French."},
            {"role": "user", "content": "Hello"},
        ],
        max_tokens=40,
        temperature=0.7,
        top_p=0.8,
        timeout_s=12.5,
    )

    assert response.content == "Bonjour"
    assert response.response_id == "cmpl-mistral-1"
    assert response.usage is not None
    assert response.usage.total_tokens == 30
    assert response.cost_input == pytest.approx(0.0000015)
    assert response.cost_output == pytest.approx(0.000012)
    assert response.cost_total == pytest.approx(0.0000135)

    request = transport.requests[0]
    assert request.url == "https://api.mistral.ai/v1/responses"
    assert request.headers_dict() == {
        "Authorization": "Bearer mistral-test-key",
        "Content-Type": "application/json",
    }
    assert request.timeout == 12.5
    assert request.payload == {
        "model": "mistral-small-2603",
        "instructions": "Reply in French.",
        "input": [{"role": "user", "content": "Hello"}],
        "max_output_tokens": 40,
        "temperature": 0.7,
        "top_p": 0.8,
        "reasoning": {"effort": "none"},
        "store": False,
    }


@pytest.mark.integration
def test_mistral_accepts_previous_response_without_serializing_it(
    mistral_runtime,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-small-2603",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "model": "mistral-small-2603",
            "choices": [{"message": {"content": "Bonjour"}}],
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [{"role": "user", "content": "Hello"}],
        previous_response=ChatResponse(response_id="cmpl-previous"),
    )

    assert response.content == "Bonjour"
    assert "previous_response" not in transport.requests[0].payload


@pytest.mark.integration
def test_mistral_serializes_image_bytes_and_urls_in_vision_format(
    mistral_runtime: RegistrySpec,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "model": "mistral-large-2512",
            "choices": [{"message": {"content": "A blue square."}}],
        }
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [
            UserMessage(
                "Describe these images.",
                files=[
                    ImagePart(data=b"png", media_type="image/png"),
                    ImagePart(url="https://example.com/image.jpg"),
                ],
            )
        ]
    )

    assert response.content == "A blue square."
    assert transport.requests[0].payload["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Describe these images."},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,cG5n",
                    "detail": "auto",
                },
                {
                    "type": "input_image",
                    "image_url": "https://example.com/image.jpg",
                    "detail": "auto",
                },
            ],
        }
    ]


@pytest.mark.integration
def test_mistral_processes_document_bytes_and_urls_through_ocr(
    mistral_runtime: RegistrySpec,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# One"}],
                "usage_info": {"pages_processed": 1},
            },
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Two"}, {"markdown": "More"}],
                "usage_info": {"pages_processed": 3},
            },
            {
                "model": "mistral-large-2512",
                "choices": [{"message": {"content": "A summary."}}],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ],
    )
    adapter.adapter._sync_transport = transport

    response = adapter.chat(
        [
            UserMessage(
                "Summarize these documents.",
                files=[
                    DocumentPart(data=b"%PDF", media_type="application/pdf"),
                    DocumentPart(url="https://example.com/two.pdf"),
                ],
            )
        ]
    )

    assert response.content == "A summary."
    assert response.cost_input == pytest.approx(0.000001)
    assert response.cost_output == pytest.approx(0.0000045)
    assert response.cost_total == pytest.approx(0.0160055)
    assert response.cost_breakdown is not None
    assert [
        (item.operation, item.model, item.unit, item.quantity, item.rate, item.cost)
        for item in response.cost_breakdown
    ] == [
        ("ocr", "mistral-ocr-4-1", "page", 1.0, 0.004, 0.004),
        ("ocr", "mistral-ocr-4-1", "page", 3.0, 0.004, 0.012),
    ]
    assert [request.url for request in transport.requests] == [
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/responses",
    ]
    assert transport.requests[0].payload == {
        "model": "mistral-ocr-4-1",
        "document": {
            "type": "document_url",
            "document_url": "data:application/pdf;base64,JVBERg==",
        },
    }
    assert transport.requests[1].payload == {
        "model": "mistral-ocr-4-1",
        "document": {
            "type": "document_url",
            "document_url": "https://example.com/two.pdf",
        },
    }
    assert transport.requests[2].payload["input"] == [{
        "role": "user",
        "content": (
            "Summarize these documents.\n\n"
            "<document index=\"1\">\n# One\n</document>\n\n"
            "<document index=\"2\">\n# Two\n\n---\n\nMore\n</document>"
        ),
    }]


@pytest.mark.integration
def test_mistral_keeps_known_ocr_costs_when_another_usage_is_unavailable(
    mistral_runtime,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Known"}],
                "usage_info": {"pages_processed": 1},
            },
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Unknown"}],
            },
            {
                "model": "mistral-large-2512",
                "choices": [{"message": {"content": "A summary."}}],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ],
    )

    response = adapter.chat(
        [
            UserMessage(
                "Summarize these documents.",
                files=[
                    DocumentPart(url="https://example.com/known.pdf"),
                    DocumentPart(url="https://example.com/unknown.pdf"),
                ],
            )
        ]
    )

    assert response.cost_input == pytest.approx(0.000001)
    assert response.cost_output == pytest.approx(0.0000045)
    assert response.cost_total is None
    assert response.cost_breakdown is not None
    assert [item.quantity for item in response.cost_breakdown] == [1.0]


@pytest.mark.integration
def test_mistral_omits_total_when_the_ocr_meter_is_unavailable(
    mistral_runtime,
    monkeypatch,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    monkeypatch.setattr(adapter.adapter, "_ocr_meter", lambda: None)
    adapter.adapter._sync_transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Meterless"}],
                "usage_info": {"pages_processed": 1},
            },
            {
                "model": "mistral-large-2512",
                "choices": [{"message": {"content": "A summary."}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
            },
        ],
    )

    response = adapter.chat(
        [
            UserMessage(
                "Summarize this document.",
                files=[DocumentPart(url="https://example.com/meterless.pdf")],
            )
        ]
    )

    assert response.cost_breakdown == []
    assert response.cost_total is None


@pytest.mark.unit
def test_mistral_prepared_documents_retain_ocr_usage_and_meter(mistral_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# One"}],
                "usage_info": {"pages_processed": 1},
            },
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Two"}],
                "usage_info": {"pages_processed": 3},
            },
        ],
    )
    adapter.adapter._sync_transport = transport

    prepared = adapter.adapter._prepare_document_messages(
        [
            UserMessage(
                "Summarize these documents.",
                files=[
                    DocumentPart(data=b"%PDF", media_type="application/pdf"),
                    DocumentPart(url="https://example.com/two.pdf"),
                ],
            )
        ],
        timeout_s=None,
    )

    assert [operation.model for operation in prepared.ocr_operations] == [
        "mistral-ocr-4-1",
        "mistral-ocr-4-1",
    ]
    assert [operation.pages_processed for operation in prepared.ocr_operations] == [
        1,
        3,
    ]
    assert all(operation.meter is not None for operation in prepared.ocr_operations)
    assert [operation.meter.rate for operation in prepared.ocr_operations] == [
        0.004,
        0.004,
    ]
    assert prepared.messages.to_openai()[0]["content"] == (
        "Summarize these documents.\n\n"
        "<document index=\"1\">\n# One\n</document>\n\n"
        "<document index=\"2\">\n# Two\n</document>"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("usage_info", "expected_pages"),
    [
        ({"pages_processed": 0}, 0),
        (None, None),
        ({}, None),
        ({"pages_processed": -1}, None),
        ({"pages_processed": True}, None),
    ],
)
def test_mistral_prepared_documents_mark_missing_or_malformed_ocr_usage_unavailable(
    mistral_runtime,
    usage_info,
    expected_pages,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    ocr_response = {
        "model": "mistral-ocr-4-1",
        "pages": [{"markdown": "# One"}],
    }
    if usage_info is not None:
        ocr_response["usage_info"] = usage_info
    adapter.adapter._sync_transport = FakeSyncTransport({}, responses=[ocr_response])

    prepared = adapter.adapter._prepare_document_messages(
        [
            UserMessage(
                "Summarize this document.",
                files=[DocumentPart(url="https://example.com/one.pdf")],
            )
        ],
        timeout_s=None,
    )

    assert prepared.ocr_operations[0].pages_processed == expected_pages
    assert prepared.ocr_operations[0].meter is not None


@pytest.mark.unit
def test_mistral_prepared_documents_leave_documentless_messages_unchanged(mistral_runtime):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )

    prepared = adapter.adapter._prepare_document_messages(
        [UserMessage("No documents.")],
        timeout_s=None,
    )

    assert prepared.ocr_operations == ()
    assert prepared.messages.to_openai() == [
        {"role": "user", "content": "No documents."}
    ]


@pytest.mark.integration
def test_mistral_normalizes_tool_calls_and_thinking(
    mistral_runtime: RegistrySpec,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-medium-3-5",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "id": "cmpl-mistral-2",
            "model": "mistral-medium-3-5",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [
                                    {"type": "text", "text": "Need weather."}
                                ],
                            },
                            {"type": "text", "text": '{"city":"Paris"}'},
                        ],
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Paris"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 6},
        }
    )
    adapter.adapter._sync_transport = transport
    tool = ToolSpec(
        name="get_weather",
        description="Get a weather report",
        json_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )

    response = adapter.chat(
        [{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[tool],
        tool_choice="get_weather",
        json_schema=None,
        reasoning_level="high",
        capture_reasoning=True,
    )

    assert response.content == '{"city":"Paris"}'
    assert response.tool_calls is not None
    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "Paris"}
    assert [event.text for event in response.reasoning_events] == ["Need weather."]
    assert response.usage is not None
    assert response.usage.total_tokens == 11
    assert transport.requests[0].payload["reasoning"]["effort"] == "high"
    assert transport.requests[0].payload["tool_choice"] == {
        "type": "function", "name": "get_weather",
    }


@pytest.mark.integration
def test_mistral_uses_official_json_schema_payload_shape(mistral_runtime: RegistrySpec) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-small-2603",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {
            "model": "mistral-small-2603",
            "choices": [{"message": {"content": '{"answer":"Bonjour"}'}}],
        }
    )
    adapter.adapter._sync_transport = transport
    response = adapter.chat(
        [{"role": "user", "content": "Reply as JSON."}],
        json_schema=FLAT_OBJECT_SCHEMA,
    )

    assert response.parsed_json == {"answer": "Bonjour"}
    assert transport.requests[0].payload["text"]["format"] == {
        "type": "json_schema",
        "name": "response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    }


@pytest.mark.integration
def test_mistral_streams_text_tools_reasoning_and_usage(mistral_runtime: RegistrySpec) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-small-2603",
        api_key="mistral-test-key",
    )
    transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Stream document"}],
                "usage_info": {"pages_processed": 2},
            }
        ],
        events=[
            SSEEvent(
                event=None,
                data={
                    "id": "cmpl-mistral-stream-1",
                    "created": 1_700_000_001,
                    "model": "mistral-small-2603",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": [
                                    {
                                        "type": "thinking",
                                        "thinking": [
                                            {"type": "text", "text": "Plan answer."}
                                        ],
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
            ),
            SSEEvent(
                event=None,
                data={
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": [{"type": "text", "text": "Bon"}],
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_weather",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ]
                },
            ),
            SSEEvent(
                event=None,
                data={
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "jour",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": '"Paris"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 6,
                        "total_tokens": 11,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            ),
        ],
    )
    adapter.adapter._sync_transport = transport
    deltas = []
    chunks = []
    reasoning = []
    tools = []
    completed = []

    streamed = list(
        adapter.stream_chat(
            [
                UserMessage(
                    "Say hello.",
                    files=[DocumentPart(url="https://example.com/stream.pdf")],
                )
            ],
            buffer_chars=3,
            capture_reasoning=True,
            on_delta=deltas.append,
            on_chunk=chunks.append,
            on_reasoning=reasoning.append,
            on_tool_call=tools.append,
            on_done=completed.append,
        )
    )

    assert streamed == ["Bon", "jou", "r"]
    assert deltas == streamed
    assert [chunk.text for chunk in chunks] == streamed
    assert chunks[1].usage is not None
    assert chunks[1].usage.total_tokens == 11
    assert [event.text for event in reasoning] == ["Plan answer."]
    assert len(tools) == 1
    assert tools[0].name == "get_weather"
    assert tools[0].arguments == {"city": "Paris"}
    assert len(completed) == 1
    response = completed[0]
    assert response.content == "Bonjour"
    assert response.response_id == "cmpl-mistral-stream-1"
    assert response.usage is not None
    assert response.usage.total_tokens == 11
    assert response.cost_total == pytest.approx(0.00800435)
    assert response.cost_breakdown is not None
    assert [item.quantity for item in response.cost_breakdown] == [2.0]

    assert [request.url for request in transport.requests] == [
        "https://api.mistral.ai/v1/ocr"
    ]
    stream_request = transport.stream_requests[0]
    assert stream_request.timeout is None
    assert stream_request.payload["stream"] is True
    assert "stream_options" not in stream_request.payload


@pytest.mark.integration
def test_mistral_async_chat_and_stream_use_shared_async_transport(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-small-2603",
        api_key="mistral-test-key",
    )
    request_calls = []
    stream_calls = []

    async def fake_async_request(url, **kwargs):
        request_calls.append((url, kwargs))
        return {
            "id": "cmpl-mistral-async-1",
            "model": "mistral-small-2603",
            "choices": [{"message": {"content": "Async hello"}}],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }

    def fake_async_stream_request(url, **kwargs):
        stream_calls.append((url, kwargs))

        async def events():
            yield SSEEvent(
                event=None,
                data={
                    "id": "cmpl-mistral-async-stream-1",
                    "model": "mistral-small-2603",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Async "},
                            "finish_reason": None,
                        }
                    ],
                },
            )
            yield SSEEvent(
                event=None,
                data={
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "stream"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 4,
                        "total_tokens": 6,
                    },
                },
            )

        return events()

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )
    monkeypatch.setattr(
        mistral_async_client_module,
        "async_stream_request",
        fake_async_stream_request,
    )

    async def run_requests():
        response = await adapter.achat(
            [{"role": "user", "content": "Say hello."}],
            timeout_s=7.5,
        )
        deltas = []
        completed = []

        async def on_delta(text):
            deltas.append(text)

        async def on_done(chat_response):
            completed.append(chat_response)

        streamed = [
            text
            async for text in adapter.astream_chat(
                [{"role": "user", "content": "Stream hello."}],
                timeout_s=8.5,
                on_delta=on_delta,
                on_done=on_done,
            )
        ]
        return response, streamed, deltas, completed

    response, streamed, deltas, completed = asyncio.run(run_requests())

    assert response.content == "Async hello"
    assert streamed == ["Async ", "stream"]
    assert deltas == streamed
    assert completed[0].content == "Async stream"
    assert completed[0].usage is not None
    assert completed[0].usage.total_tokens == 6
    assert request_calls == [
        (
            "https://api.mistral.ai/v1/responses",
            {
                "headers": {
                    "Authorization": "Bearer mistral-test-key",
                    "Content-Type": "application/json",
                },
                "payload": {
                    "model": "mistral-small-2603",
                    "input": [{"role": "user", "content": "Say hello."}],
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "reasoning": {"effort": "none"},
                    "store": False,
                },
                "timeout": 7.5,
                "http_error_handler": adapter.adapter._handle_http_error,
            },
        )
    ]
    assert stream_calls[0][0] == "https://api.mistral.ai/v1/responses"
    assert stream_calls[0][1]["timeout"] == 8.5
    assert stream_calls[0][1]["payload"]["stream"] is True
    assert "stream_options" not in stream_calls[0][1]["payload"]


@pytest.mark.integration
def test_mistral_async_chat_processes_document_through_ocr(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    request_calls = []

    async def fake_async_request(url, **kwargs):
        request_calls.append((url, kwargs))
        if url == "https://api.mistral.ai/v1/ocr":
            return {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# Async document"}],
                "usage_info": {"pages_processed": 2},
            }
        return {
            "model": "mistral-large-2512",
            "choices": [{"message": {"content": "Async summary."}}],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )

    response = asyncio.run(
        adapter.achat(
            [
                UserMessage(
                    "Summarize this document.",
                    files=[
                        DocumentPart(
                            data=b"%PDF",
                            media_type="application/pdf",
                        )
                    ],
                )
            ]
        )
    )

    assert response.content == "Async summary."
    assert response.cost_total == pytest.approx(0.0080055)
    assert response.cost_breakdown is not None
    assert [item.quantity for item in response.cost_breakdown] == [2.0]
    assert [url for url, _ in request_calls] == [
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/responses",
    ]
    assert request_calls[1][1]["payload"]["input"] == [{
        "role": "user",
        "content": (
            "Summarize this document.\n\n"
            "<document index=\"1\">\n# Async document\n</document>"
        ),
    }]


@pytest.mark.integration
def test_mistral_large_4_async_pdf_urls_and_bytes_use_ocr(mistral_runtime: RegistrySpec, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    request_calls = []

    async def fake_async_request(url, **kwargs):
        request_calls.append((url, kwargs))
        if url == "https://api.mistral.ai/v1/ocr":
            document = kwargs["payload"]["document"]["document_url"]
            markdown = "# Bytes PDF" if document.startswith("data:") else "# URL PDF"
            return {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": markdown}],
                "usage_info": {"pages_processed": 1},
            }
        return {
            "id": "cmpl-mistral-large-4-async-pdf",
            "model": "mistral-large-4",
            "choices": [{"message": {"content": "Async PDF summary."}}],
        }

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )

    response = asyncio.run(
        adapter.achat(
            [
                UserMessage(
                    "Summarize these PDFs.",
                    files=[
                        DocumentPart(data=b"%PDF", media_type="application/pdf"),
                        DocumentPart(url="https://example.com/async.pdf"),
                    ],
                )
            ]
        )
    )

    assert response.response_id == "cmpl-mistral-large-4-async-pdf"
    assert response.content == "Async PDF summary."
    assert [url for url, _ in request_calls] == [
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/ocr",
        "https://api.mistral.ai/v1/responses",
    ]
    assert [call[1]["payload"]["model"] for call in request_calls] == [
        "mistral-ocr-4-1",
        "mistral-ocr-4-1",
        "mistral-large-4-0",
    ]
    assert request_calls[0][1]["payload"]["document"]["document_url"] == (
        "data:application/pdf;base64,JVBERg=="
    )
    assert request_calls[1][1]["payload"]["document"]["document_url"] == (
        "https://example.com/async.pdf"
    )
    chat_payload = request_calls[2][1]["payload"]
    assert chat_payload["model"] == "mistral-large-4-0"
    assert chat_payload["input"] == [{
        "role": "user",
        "content": (
            "Summarize these PDFs.\n\n"
            "<document index=\"1\">\n# Bytes PDF\n</document>\n\n"
            "<document index=\"2\">\n# URL PDF\n</document>"
        ),
    }]


@pytest.mark.integration
def test_mistral_async_stream_includes_ocr_costs(mistral_runtime: RegistrySpec, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-2512",
        api_key="mistral-test-key",
    )
    request_calls = []
    stream_calls = []

    async def fake_async_request(url, **kwargs):
        request_calls.append((url, kwargs))
        return {
            "model": "mistral-ocr-4-1",
            "pages": [{"markdown": "# Async stream document"}],
            "usage_info": {"pages_processed": 2},
        }

    def fake_async_stream_request(url, **kwargs):
        stream_calls.append((url, kwargs))

        async def events():
            yield SSEEvent(
                event=None,
                data={
                    "id": "cmpl-mistral-async-stream-ocr",
                    "model": "mistral-large-2512",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Async summary."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 3,
                        "total_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            )

        return events()

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )
    monkeypatch.setattr(
        mistral_async_client_module,
        "async_stream_request",
        fake_async_stream_request,
    )

    async def stream_document():
        completed = []
        streamed = [
            text
            async for text in adapter.astream_chat(
                [
                    UserMessage(
                        "Summarize this document.",
                        files=[DocumentPart(url="https://example.com/async-stream.pdf")],
                    )
                ],
                on_done=completed.append,
            )
        ]
        return streamed, completed

    streamed, completed = asyncio.run(stream_document())

    assert streamed == ["Async summary."]
    assert [url for url, _ in request_calls] == ["https://api.mistral.ai/v1/ocr"]
    assert stream_calls[0][0] == "https://api.mistral.ai/v1/responses"
    assert len(completed) == 1
    response = completed[0]
    assert response.cost_total == pytest.approx(0.0080055)
    assert response.cost_breakdown is not None
    assert [item.quantity for item in response.cost_breakdown] == [2.0]


@pytest.mark.unit
def test_mistral_maps_context_errors_to_shared_error_hierarchy() -> None:
    with pytest.raises(LLMAPITokenLimitError):
        mistral_sync_client_module.MistralSyncClient._raise_mapped_error(
            status_code=400,
            error_type="context_length_exceeded",
            detail="context is too long",
            error_rules=MISTRAL_ERROR_POLICY,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "usage",
        "expected_input",
        "expected_output",
        "expected_total",
        "expected_cache",
    ),
    [
        ({"output_tokens": 13}, None, 13, None, None),
        (
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0},
            },
            0,
            0,
            0,
            0,
        ),
    ],
    ids=["input-omitted", "reported-zero"],
)
def test_mistral_preserves_omitted_and_reported_zero_usage(
    usage: dict[str, int | dict[str, int]],
    expected_input: int | None,
    expected_output: int | None,
    expected_total: int | None,
    expected_cache: int | None,
) -> None:
    parsed = MistralAdapter._parse_responses_usage(usage)

    assert parsed is not None
    assert parsed.input_tokens == expected_input
    assert parsed.output_tokens == expected_output
    assert parsed.total_tokens == expected_total
    assert parsed.cached_tokens == expected_cache


@pytest.mark.unit
@pytest.mark.parametrize("cached_tokens", [-1, True, 1.5, "2"])
def test_mistral_rejects_malformed_automatic_cache_counts(cached_tokens: int | bool | float | str | None) -> None:
    with pytest.raises(LLMAPIClientError, match="cached_tokens"):
        MistralAdapter._parse_responses_usage(
            {
                "input_tokens": 10,
                "output_tokens": 2,
                "input_tokens_details": {"cached_tokens": cached_tokens},
            }
        )


@pytest.mark.integration
def test_mistral_sync_async_and_stream_share_cache_read_accounting(
    mistral_runtime,
    monkeypatch,
):
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "total_tokens": 105,
        "prompt_tokens_details": {"cached_tokens": 20},
    }
    response_payload = {
        "id": "cmpl-mistral-cache-parity",
        "model": "mistral-small-2603",
        "choices": [{"message": {"content": "cached"}}],
        "usage": usage,
    }
    stream_events = [
        SSEEvent(
            event=None,
            data={
                "id": response_payload["id"],
                "model": response_payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "cached"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            },
        )
    ]
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-small-2603",
        api_key="mistral-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        response_payload,
        events=stream_events,
    )
    sync_response = adapter.chat([{"role": "user", "content": "cached"}])
    completed = []
    list(
        adapter.stream_chat(
            [{"role": "user", "content": "cached"}],
            on_done=completed.append,
        )
    )

    async def fake_async_request(url, **kwargs):
        return response_payload

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )
    async_response = asyncio.run(
        adapter.achat([{"role": "user", "content": "cached"}])
    )

    expected_input_cost = (80 * 0.15 + 20 * 0.015) / 1_000_000
    expected_output_cost = 5 * 0.6 / 1_000_000
    for result in (sync_response, async_response, completed[0]):
        assert result.usage is not None
        assert result.usage.input_tokens == 100
        assert result.usage.output_tokens == 5
        assert result.usage.total_tokens == 105
        assert result.usage.cached_tokens == 20
        assert result.usage.cache_write_tokens is None
        assert result.cost_input == pytest.approx(expected_input_cost)
        assert result.cost_output == pytest.approx(expected_output_cost)
        assert result.cost_total == pytest.approx(
            expected_input_cost + expected_output_cost
        )


@pytest.mark.integration
def test_mistral_large_4_sync_async_and_stream_usage_cost_parity(
    mistral_runtime,
    monkeypatch,
):
    usage = {
        "prompt_tokens": 100_000,
        "completion_tokens": 10_000,
        "total_tokens": 110_000,
        "prompt_tokens_details": {"cached_tokens": 50_000},
    }
    response_payload = {
        "id": "cmpl-mistral-large-4-usage-parity",
        "model": "mistral-large-4",
        "choices": [{"message": {"content": "cached"}}],
        "usage": usage,
    }
    stream_event = SSEEvent(
        event=None,
        data={
            "id": response_payload["id"],
            "model": response_payload["model"],
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "cached"},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        },
    )
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        response_payload,
        events=[stream_event],
    )

    sync_response = adapter.chat([{"role": "user", "content": "cached"}])
    sync_completed = []
    list(
        adapter.stream_chat(
            [{"role": "user", "content": "cached"}],
            on_done=sync_completed.append,
        )
    )

    async def fake_async_request(url, **kwargs):
        return response_payload

    def fake_async_stream_request(url, **kwargs):
        async def events():
            yield stream_event

        return events()

    monkeypatch.setattr(
        mistral_async_client_module,
        "async_request",
        fake_async_request,
    )
    monkeypatch.setattr(
        mistral_async_client_module,
        "async_stream_request",
        fake_async_stream_request,
    )

    async def run_async_modes():
        async_response = await adapter.achat(
            [{"role": "user", "content": "cached"}]
        )
        async_completed = []
        async for _ in adapter.astream_chat(
            [{"role": "user", "content": "cached"}],
            on_done=async_completed.append,
        ):
            pass
        return async_response, async_completed

    async_response, async_completed = asyncio.run(run_async_modes())

    for result in (
        sync_response,
        async_response,
        sync_completed[0],
        async_completed[0],
    ):
        assert result.usage is not None
        assert result.usage.input_tokens == 100_000
        assert result.usage.output_tokens == 10_000
        assert result.usage.total_tokens == 110_000
        assert result.usage.cached_tokens == 50_000
        assert result.usage.cache_write_tokens is None
        assert result.cost_input == pytest.approx(0.0385)
        assert result.cost_output == pytest.approx(0.0210)
        assert result.cost_total == pytest.approx(0.0595)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("usage", "expected_input", "expected_output", "expected_total"),
    [
        (
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            0.0,
            0.0,
            0.0,
        ),
        ({"completion_tokens": 10_000, "total_tokens": 10_000}, None, None, None),
        (
            {
                "prompt_tokens": 100_000,
                "total_tokens": 100_000,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            pytest.approx(0.0700),
            None,
            None,
        ),
        (
            {
                "prompt_tokens": 100_000,
                "completion_tokens": 10_000,
                "total_tokens": 110_000,
            },
            None,
            pytest.approx(0.0210),
            None,
        ),
        (
            {
                "prompt_tokens": 10,
                "completion_tokens": 10_000,
                "total_tokens": 10_010,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
            None,
            pytest.approx(0.0210),
            None,
        ),
    ],
    ids=[
        "reported-zero",
        "input-missing",
        "output-missing",
        "cache-read-missing",
        "cache-read-exceeds-prompt",
    ],
)
def test_mistral_large_4_usage_cost_handles_zero_and_incomplete_counts(
    mistral_runtime,
    usage,
    expected_input,
    expected_output,
    expected_total,
):
    response_payload = {
        "id": "cmpl-mistral-large-4-incomplete-usage",
        "model": "mistral-large-4",
        "choices": [{"message": {"content": "Done"}}],
        "usage": usage,
    }
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(response_payload)

    response = adapter.chat([{"role": "user", "content": "Count tokens"}])

    assert response.usage is not None
    assert response.usage.cache_write_tokens is None
    if "prompt_tokens" in usage:
        assert response.usage.input_tokens == usage["prompt_tokens"]
    else:
        assert response.usage.input_tokens is None
    if "completion_tokens" in usage:
        assert response.usage.output_tokens == usage["completion_tokens"]
    else:
        assert response.usage.output_tokens is None
    if "prompt_tokens_details" in usage:
        assert response.usage.cached_tokens == usage["prompt_tokens_details"][
            "cached_tokens"
        ]
    else:
        assert response.usage.cached_tokens is None
    assert response.cost_input == expected_input
    assert response.cost_output == expected_output
    assert response.cost_total == expected_total


@pytest.mark.integration
def test_mistral_large_4_absent_usage_keeps_usage_and_costs_unknown(mistral_runtime):
    response_payload = {
        "id": "cmpl-mistral-large-4-no-usage",
        "model": "mistral-large-4",
        "choices": [{"message": {"content": "Done"}}],
    }
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(response_payload)

    response = adapter.chat([{"role": "user", "content": "No usage"}])

    assert response.usage is None
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total is None


@pytest.mark.integration
@pytest.mark.parametrize("api_kind", ["sync", "async", "sync-stream", "async-stream"])
def test_mistral_large_4_pdf_ocr_costs_finalize_for_all_chat_modes(
    mistral_runtime: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    api_kind: str,
) -> None:
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    pdfs = [
        DocumentPart(data=b"%PDF first", media_type="application/pdf"),
        DocumentPart(url="https://example.com/second.pdf"),
    ]
    token_usage = {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "total_tokens": 110,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    response_payload = {
        "id": "cmpl-mistral-large-4-ocr-costs",
        "model": "mistral-large-4",
        "choices": [{"message": {"content": "PDF summary."}}],
        "usage": token_usage,
    }
    ocr_payloads = [
        {
            "model": "mistral-ocr-4-1",
            "pages": [{"markdown": "# first"}],
            "usage_info": {"pages_processed": 2},
        },
        {
            "model": "mistral-ocr-4-1",
            "pages": [{"markdown": "# second"}],
            "usage_info": {"pages_processed": 5},
        },
    ]
    stream_event = SSEEvent(
        event=None,
        data={
            "id": response_payload["id"],
            "model": "mistral-large-4",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "PDF summary."},
                    "finish_reason": "stop",
                }
            ],
            "usage": token_usage,
        },
    )
    request_urls = []

    def fake_sync_transport():
        transport = FakeSyncTransport(
            {},
            responses=[*ocr_payloads, response_payload],
            events=[stream_event],
        )
        adapter.adapter._sync_transport = transport
        return transport

    def fake_async_calls():
        async def fake_async_request(url, **kwargs):
            request_urls.append(url)
            if url.endswith("/ocr"):
                return ocr_payloads.pop(0)
            return response_payload

        def fake_async_stream_request(url, **kwargs):
            request_urls.append(url)

            async def events():
                yield stream_event

            return events()

        monkeypatch.setattr(
            mistral_async_client_module,
            "async_request",
            fake_async_request,
        )
        monkeypatch.setattr(
            mistral_async_client_module,
            "async_stream_request",
            fake_async_stream_request,
        )

    if api_kind.startswith("sync"):
        transport = fake_sync_transport()
        completed = []
        if api_kind == "sync":
            response = adapter.chat([UserMessage("Summarize these PDFs.", files=pdfs)])
        else:
            list(
                adapter.stream_chat(
                    [UserMessage("Summarize these PDFs.", files=pdfs)],
                    on_done=completed.append,
                )
            )
            response = completed[0]
        if api_kind == "sync":
            assert [request.url for request in transport.requests] == [
                "https://api.mistral.ai/v1/ocr",
                "https://api.mistral.ai/v1/ocr",
                "https://api.mistral.ai/v1/responses",
            ]
        else:
            assert [request.url for request in transport.requests] == [
                "https://api.mistral.ai/v1/ocr",
                "https://api.mistral.ai/v1/ocr",
            ]
            assert [request.url for request in transport.stream_requests] == [
                "https://api.mistral.ai/v1/responses"
            ]
    else:
        fake_async_calls()
        completed = []

        async def run_async_mode():
            if api_kind == "async":
                return await adapter.achat(
                    [UserMessage("Summarize these PDFs.", files=pdfs)]
                )
            async for _ in adapter.astream_chat(
                [UserMessage("Summarize these PDFs.", files=pdfs)],
                on_done=completed.append,
            ):
                pass
            return completed[0]

        response = asyncio.run(run_async_mode())
        assert request_urls == [
            "https://api.mistral.ai/v1/ocr",
            "https://api.mistral.ai/v1/ocr",
            "https://api.mistral.ai/v1/responses",
        ]

    assert response.content == "PDF summary."
    assert response.cost_input == pytest.approx(100 * 0.70 / 1_000_000)
    assert response.cost_output == pytest.approx(10 * 2.10 / 1_000_000)
    assert response.cost_breakdown is not None
    assert [
        (item.operation, item.model, item.unit, item.quantity, item.rate, item.cost)
        for item in response.cost_breakdown
    ] == [
        ("ocr", "mistral-ocr-4-1", "page", 2.0, 0.004, 0.008),
        ("ocr", "mistral-ocr-4-1", "page", 5.0, 0.004, 0.020),
    ]
    assert response.cost_total == pytest.approx(0.028091)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("bad_usage_info", "expected_known_quantities"),
    [
        (None, [2.0]),
        ({"pages_processed": "unknown"}, [2.0]),
    ],
    ids=["missing-page-count", "malformed-page-count"],
)
def test_mistral_large_4_pdf_ocr_incomplete_page_usage_keeps_known_lines(
    mistral_runtime,
    bad_usage_info,
    expected_known_quantities,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    ocr_payloads = [
        {
            "model": "mistral-ocr-4-1",
            "pages": [{"markdown": "# known"}],
            "usage_info": {"pages_processed": 2},
        },
        {
            "model": "mistral-ocr-4-1",
            "pages": [{"markdown": "# unknown count, still has markdown"}],
        },
    ]
    if bad_usage_info is not None:
        ocr_payloads[1]["usage_info"] = bad_usage_info
    ocr_payloads.append(
        {
            "model": "mistral-large-4",
            "choices": [{"message": {"content": "PDF summary."}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
    )
    adapter.adapter._sync_transport = FakeSyncTransport({}, responses=ocr_payloads)

    response = adapter.chat(
        [
            UserMessage(
                "Summarize these PDFs.",
                files=[
                    DocumentPart(url="https://example.com/known.pdf"),
                    DocumentPart(url="https://example.com/unknown.pdf"),
                ],
            )
        ]
    )

    assert response.cost_input == pytest.approx(0.000070)
    assert response.cost_output == pytest.approx(0.000021)
    assert response.cost_breakdown is not None
    assert [item.quantity for item in response.cost_breakdown] == expected_known_quantities
    assert response.cost_total is None


@pytest.mark.integration
def test_mistral_large_4_pdf_ocr_unavailable_meter_keeps_token_costs(
    mistral_runtime,
    monkeypatch,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    monkeypatch.setattr(adapter.adapter, "_ocr_meter", lambda: None)
    adapter.adapter._sync_transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# metered pages, unavailable meter"}],
                "usage_info": {"pages_processed": 3},
            },
            {
                "model": "mistral-large-4",
                "choices": [{"message": {"content": "PDF summary."}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ],
    )

    response = adapter.chat(
        [
            UserMessage(
                "Summarize this PDF.",
                files=[DocumentPart(url="https://example.com/meterless.pdf")],
            )
        ]
    )

    assert response.cost_input == pytest.approx(0.000070)
    assert response.cost_output == pytest.approx(0.000021)
    assert response.cost_breakdown == []
    assert response.cost_total is None


@pytest.mark.integration
def test_mistral_large_4_pdf_ocr_keeps_output_cost_when_cache_usage_is_missing(
    mistral_runtime,
):
    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="mistral-large-4",
        api_key="mistral-test-key",
    )
    adapter.adapter._sync_transport = FakeSyncTransport(
        {},
        responses=[
            {
                "model": "mistral-ocr-4-1",
                "pages": [{"markdown": "# known page count"}],
                "usage_info": {"pages_processed": 4},
            },
            {
                "model": "mistral-large-4",
                "choices": [{"message": {"content": "PDF summary."}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                },
            },
        ],
    )

    response = adapter.chat(
        [
            UserMessage(
                "Summarize this PDF.",
                files=[DocumentPart(url="https://example.com/incomplete.pdf")],
            )
        ]
    )

    assert response.cost_input is None
    assert response.cost_output == pytest.approx(0.000021)
    assert response.cost_breakdown is not None
    assert [
        (item.operation, item.model, item.unit, item.quantity, item.rate, item.cost)
        for item in response.cost_breakdown
    ] == [("ocr", "mistral-ocr-4-1", "page", 4.0, 0.004, 0.016)]
    assert response.cost_total is None
