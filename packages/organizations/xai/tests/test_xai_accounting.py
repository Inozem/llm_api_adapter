"""Characterize xAI usage and exact-cost normalization boundaries."""

from __future__ import annotations

from pathlib import Path
import sys
from types import MappingProxyType
from typing import Any

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter_xai.adapter import XAIAdapter
from llm_api_adapter_xai.streaming import XAIResponsesStreamParser
from llm_api_adapter_xai.usage import _normalize_usage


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
