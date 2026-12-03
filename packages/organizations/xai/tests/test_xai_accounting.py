"""Characterize xAI usage and exact-cost normalization boundaries."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier
from types import MappingProxyType
from typing import Any

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.universal_adapter as universal_module
from llm_api_adapter.llm_registry.llm_registry import Pricing, PricingTier, RegistrySpec
from llm_api_adapter.llms.transports import SSEEvent
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry
from llm_api_adapter_xai import usage as xai_usage
from llm_api_adapter_xai.adapter import XAIAdapter
from llm_api_adapter_xai.clients.async_client import XAIResponsesAsyncClient
from llm_api_adapter_xai.clients.sync_client import XAIResponsesSyncClient
from llm_api_adapter_xai.plugin import PLUGIN
from llm_api_adapter_xai.streaming import XAIResponsesStreamParser
from llm_api_adapter_xai.usage import _normalize_usage


@pytest.fixture
def xai_runtime(monkeypatch):
    registry = RegistrySpec()
    assert PLUGIN.model_metadata is not None
    assert registry.register_organization_metadata(PLUGIN.model_metadata)
    providers = ServiceProviderRegistry()
    PLUGIN.register(providers)
    monkeypatch.setattr(universal_module, "LLM_REGISTRY", registry)
    monkeypatch.setattr(universal_module, "SERVICE_PROVIDER_REGISTRY", providers)
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", registry)
    return registry


class _SyncSource:
    def __init__(self, events, barrier=None):
        self.events = iter(events)
        self.barrier = barrier
        self.waited = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.barrier is not None and not self.waited:
            self.waited = True
            self.barrier.wait(timeout=3)
        return next(self.events)

    def close(self):
        pass


class _AsyncSource:
    def __init__(self, events, barrier=None):
        self.events = iter(events)
        self.barrier = barrier
        self.waited = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.barrier is not None and not self.waited:
            self.waited = True
            await self.barrier()
        try:
            return next(self.events)
        except StopIteration:
            raise StopAsyncIteration

    async def aclose(self):
        pass


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_usage", "expected"),
    [
        ({}, (None, None, None, None)),
        ({"input_tokens": 0, "output_tokens": 0}, (0, 0, 0, None)),
        (
            {
                "input_tokens": 4,
                "output_tokens": 2,
                "total_tokens": "invalid",
            },
            (4, 2, 6, None),
        ),
        (
            {
                "input_tokens": True,
                "output_tokens": 2,
                "total_tokens": 7,
                "input_tokens_details": {"cached_tokens": 0},
            },
            (None, 2, 7, 0),
        ),
    ],
    ids=(
        "empty-snapshot",
        "explicit-zero-and-derived-total",
        "invalid-derived-total",
        "invalid-input",
    ),
)
def test_usage_normalization_preserves_unknown_zero_and_native_total_rules(
    raw_usage: dict[str, Any],
    expected: tuple[int | None, int | None, int | None, int | None],
):
    normalized = _normalize_usage(raw_usage)

    assert normalized is not None
    assert (
        normalized.input_tokens,
        normalized.output_tokens,
        normalized.total_tokens,
        normalized.cached_tokens,
    ) == expected
    assert XAIResponsesStreamParser._normalize_usage(raw_usage) == normalized


@pytest.mark.unit
@pytest.mark.parametrize(
    "input_details",
    [
        [],
        "bad",
        {"cached_tokens": None},
        {"cached_tokens": True},
        {"cached_tokens": -1},
        {"cached_tokens": 1.5},
    ],
)
def test_usage_rejects_malformed_cache_evidence(input_details: Any):
    with pytest.raises(LLMAPIClientError, match="input_tokens_details|cached_tokens"):
        XAIResponsesStreamParser._normalize_usage(
            {"input_tokens": 1, "input_tokens_details": input_details},
        )


@pytest.mark.unit
def test_usage_treats_null_cache_details_as_absent():
    normalized = XAIResponsesStreamParser._normalize_usage(
        {"input_tokens": 1, "input_tokens_details": None},
    )

    assert normalized is not None
    assert normalized.input_tokens == 1
    assert normalized.cached_tokens is None


@pytest.mark.unit
def test_cache_read_above_input_keeps_input_and_total_cost_unknown(xai_runtime):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    usage = _normalize_usage(
        {
            "input_tokens": 2,
            "output_tokens": 3,
            "total_tokens": 5,
            "input_tokens_details": {"cached_tokens": 3},
        }
    )
    response = ChatResponse(model="grok-4.7", usage=usage)

    adapter._apply_response_pricing(response)

    assert response.usage is not None
    assert response.usage.cached_tokens == 3
    assert response.usage.cache_write_tokens is None
    assert response.cost_input is None
    assert response.cost_output == pytest.approx(3 * 6 / 1_000_000)
    assert response.cost_total is None


@pytest.mark.unit
def test_caller_pricing_runs_before_exact_reported_total(monkeypatch, xai_runtime):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    adapter.pricing = Pricing(
        tiers=(
            PricingTier(
                up_to_prompt_tokens=None,
                in_per_token=0.1,
                out_per_token=0.2,
            ),
        ),
        currency="EUR",
    )

    caller_priced = ChatResponse(
        model="grok-4.7",
        usage=_normalize_usage(
            {
                "input_tokens": 2,
                "output_tokens": 3,
                "input_tokens_details": {"cached_tokens": 0},
            }
        ),
    )
    adapter._apply_response_pricing(caller_priced)
    assert caller_priced.currency == "EUR"
    assert caller_priced.cost_input == pytest.approx(0.2)
    assert caller_priced.cost_output == pytest.approx(0.6)
    assert caller_priced.cost_total == pytest.approx(0.8)

    reported = ChatResponse(
        model="grok-4.7",
        usage=caller_priced.usage,
    )
    xai_usage._attach_reported_cost_receipt(
        reported,
        {"usage": {"cost_in_usd_ticks": 5}},
    )
    base_pricing = base_adapter_module.LLMAdapterBase._apply_response_pricing
    observed_base_pricing: list[ChatResponse] = []

    def observe_base_pricing(instance, candidate):
        result = base_pricing(instance, candidate)
        if candidate is reported:
            observed_base_pricing.append(candidate)
            assert candidate.currency == "EUR"
            assert candidate.cost_input == pytest.approx(0.2)
            assert candidate.cost_output == pytest.approx(0.6)
            assert candidate.cost_total == pytest.approx(0.8)
        return result

    monkeypatch.setattr(
        base_adapter_module.LLMAdapterBase,
        "_apply_response_pricing",
        observe_base_pricing,
    )
    adapter._apply_response_pricing(reported)

    assert observed_base_pricing == [reported]
    assert reported.currency == "USD"
    assert reported.cost_input is None
    assert reported.cost_output is None
    assert reported.cost_total == pytest.approx(5 / 10_000_000_000)
    assert "_xai_reported_cost_receipt" not in reported.__dict__


@pytest.mark.unit
@pytest.mark.parametrize(
    "method",
    ["chat", "achat", "stream_chat", "astream_chat"],
)
def test_overlapping_requests_keep_reported_cost_receipts_isolated(
    monkeypatch,
    xai_runtime,
    method: str,
):
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    adapter.pricing = Pricing(
        tiers=(
            PricingTier(
                up_to_prompt_tokens=None,
                in_per_token=0.1,
                out_per_token=0.2,
            ),
        ),
        currency="EUR",
    )
    exact_ticks = 11

    def request_name(parameters):
        return "tick" if "tick-request" in repr(parameters.get("input")) else "ordinary"

    def response_for(name):
        usage = {
            "input_tokens": 2,
            "output_tokens": 1,
            "input_tokens_details": {"cached_tokens": 0},
        }
        if name == "tick":
            usage["cost_in_usd_ticks"] = exact_ticks
        return {
            "object": "response",
            "id": f"response-{name}",
            "model": "grok-4.7",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": f"output-{name}"}],
                }
            ],
            "usage": usage,
        }

    def stream_event(name):
        response = response_for(name)
        return SSEEvent(
            event="response.completed",
            data={
                "type": "response.completed",
                "usage": response["usage"],
                "response": response,
            },
        )

    names = ("tick", "ordinary")
    callback_results: dict[str, ChatResponse] = {}
    callback_receipts: list[bool] = []

    def on_done(response):
        name = response.response_id.removeprefix("response-")
        callback_results[name] = response
        callback_receipts.append("_xai_reported_cost_receipt" in response.__dict__)

    if method in {"chat", "stream_chat"}:
        barrier = Barrier(2)

        if method == "chat":
            def create(**parameters):
                barrier.wait(timeout=3)
                return response_for(request_name(parameters))

            adapter._client.create = create

            def invoke(name):
                return adapter.chat(messages=[UserMessage(f"{name}-request")])
        else:
            adapter._client.stream = lambda **parameters: _SyncSource(
                [stream_event(request_name(parameters))], barrier=barrier
            )

            def invoke(name):
                return list(
                    adapter.stream_chat(
                        messages=[UserMessage(f"{name}-request")],
                        on_done=on_done,
                    )
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = tuple(pool.map(invoke, names))
        if method == "chat":
            results = dict(zip(names, results))
    else:
        async def overlap():
            arrived = 0
            ready = asyncio.Event()

            async def wait_for_both():
                nonlocal arrived
                arrived += 1
                if arrived == 2:
                    ready.set()
                await asyncio.wait_for(ready.wait(), timeout=3)

            if method == "achat":
                async def create(**parameters):
                    await wait_for_both()
                    return response_for(request_name(parameters))

                adapter._async_client.create = create

                async def invoke(name):
                    return await adapter.achat(
                        messages=[UserMessage(f"{name}-request")]
                    )
            else:
                def stream(**parameters):
                    return _AsyncSource(
                        [stream_event(request_name(parameters))], barrier=wait_for_both
                    )

                adapter._async_client.stream = stream

                async def invoke(name):
                    return [
                        chunk
                        async for chunk in adapter.astream_chat(
                            messages=[UserMessage(f"{name}-request")],
                            on_done=on_done,
                        )
                    ]

            return await asyncio.gather(*(invoke(name) for name in names))

        results = dict(zip(names, asyncio.run(overlap())))
    if method in {"stream_chat", "astream_chat"}:
        results = callback_results

    assert set(results) == {"tick", "ordinary"}
    assert results["tick"].response_id == "response-tick"
    assert results["tick"].content == "output-tick"
    assert results["tick"].currency == "USD"
    assert results["tick"].cost_input is None
    assert results["tick"].cost_output is None
    assert results["tick"].cost_total == pytest.approx(exact_ticks / 10_000_000_000)
    assert results["ordinary"].response_id == "response-ordinary"
    assert results["ordinary"].content == "output-ordinary"
    assert results["ordinary"].currency == "EUR"
    assert results["ordinary"].cost_input == pytest.approx(0.2)
    assert results["ordinary"].cost_output == pytest.approx(0.2)
    assert results["ordinary"].cost_total == pytest.approx(0.4)
    assert all(
        "_xai_reported_cost_receipt" not in result.__dict__
        for result in results.values()
    )
    if method in {"stream_chat", "astream_chat"}:
        assert set(callback_results) == {"tick", "ordinary"}
        assert callback_receipts == [False, False]


@pytest.mark.unit
def test_reported_cost_helper_keeps_response_dict_compatibility_and_exact_total():
    response = ChatResponse(
        currency="EUR",
        cost_input=1.25,
        cost_output=2.5,
        cost_total=3.75,
    )

    assert XAIAdapter._reported_cost_in_usd_ticks(
        {"usage": {"cost_in_usd_ticks": 0}},
    ) == 0
    assert XAIAdapter._reported_cost_in_usd_ticks(
        {"usage": MappingProxyType({"cost_in_usd_ticks": 12})},
    ) is None
    XAIAdapter._apply_xai_reported_cost(response, 12)

    assert response.currency == "USD"
    assert response.cost_input is None
    assert response.cost_output is None
    assert response.cost_total == pytest.approx(12 / 10_000_000_000)


@pytest.mark.unit
@pytest.mark.parametrize("invalid_ticks", [None, -1, True, 1.5, "12"])
def test_invalid_reported_ticks_do_not_become_authoritative(invalid_ticks: Any):
    assert XAIAdapter._reported_cost_in_usd_ticks(
        {"usage": {"cost_in_usd_ticks": invalid_ticks}},
    ) is None


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("prior_ticks", "final_ticks", "expected_total"),
    [
        (None, None, 0.00002),
        (17, True, 17 / 10_000_000_000),
    ],
    ids=["top-level-snapshot-without-ticks", "last-valid-observation-wins"],
)
def test_stream_accounting_uses_event_usage_precedence_for_ticks(
    monkeypatch,
    xai_runtime,
    mode: str,
    prior_ticks: int | None,
    final_ticks: Any,
    expected_total: float,
):
    events = []
    if prior_ticks is not None:
        events.append(
            SSEEvent(
                event="response.output_text.delta",
                data={
                    "type": "response.output_text.delta",
                    "delta": "done",
                    "usage": {
                        "input_tokens": 4,
                        "output_tokens": 2,
                        "input_tokens_details": {"cached_tokens": 0},
                        "cost_in_usd_ticks": prior_ticks,
                    },
                },
            ),
        )
    events.append(
        SSEEvent(
            event="response.completed",
            data={
                "type": "response.completed",
                "usage": MappingProxyType(
                    {
                        "input_tokens": 4,
                        "output_tokens": 2,
                        "input_tokens_details": {"cached_tokens": 0},
                        "cost_in_usd_ticks": final_ticks,
                    }
                ),
                "response": {
                    "object": "response",
                    "model": "grok-4.7",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "done"}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 4,
                        "output_tokens": 2,
                        "input_tokens_details": {"cached_tokens": 0},
                        "cost_in_usd_ticks": (
                            10**400 if prior_ticks is not None else 25_000_000_000
                        ),
                    },
                },
            },
        ),
    )
    monkeypatch.setattr(
        XAIResponsesSyncClient,
        "stream",
        lambda self, **kwargs: _SyncSource(events),
    )
    monkeypatch.setattr(
        XAIResponsesAsyncClient,
        "stream",
        lambda self, **kwargs: _AsyncSource(events),
    )
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7")
    completed: list[ChatResponse] = []

    if mode == "sync":
        list(
            adapter.stream_chat(
                messages=[UserMessage("offline")],
                on_done=completed.append,
            )
        )
    else:
        async def consume():
            async for _ in adapter.astream_chat(
                messages=[UserMessage("offline")],
                on_done=completed.append,
            ):
                pass

        asyncio.run(consume())

    assert len(completed) == 1
    result = completed[0]
    assert result.cost_total == pytest.approx(expected_total), (
        f"usage={result.usage!r}, pricing={adapter.pricing!r}"
    )
    assert "_xai_reported_cost_receipt" not in result.__dict__
