"""Native xAI usage normalization and reported-cost policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from llm_api_adapter.adapters.openai_compatible.common.usage import (
    _token_count as _core_token_count,
    _usage_counter_fields,
)
from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.models.responses.chat_response import ChatResponse, Usage


@dataclass(frozen=True, repr=False)
class _ReportedCostReceipt:
    """Carry only valid native cost ticks through shared finalization."""

    ticks: int = field(repr=False)


_REPORTED_COST_RECEIPT_ATTRIBUTE = "_xai_reported_cost_receipt"


def _attach_reported_cost_receipt(
    chat_response: ChatResponse,
    raw_response: Mapping[str, Any],
) -> None:
    """Attach valid ticks privately without retaining provider response data."""
    ticks = _reported_cost_in_usd_ticks(raw_response)
    if ticks is not None:
        setattr(chat_response, _REPORTED_COST_RECEIPT_ATTRIBUTE, _ReportedCostReceipt(ticks))


def _take_reported_cost_receipt(
    chat_response: ChatResponse,
) -> _ReportedCostReceipt | None:
    """Consume the invocation receipt before returning or exposing a response."""
    return _pop_reported_cost_receipt(chat_response)


def _pop_reported_cost_receipt(
    chat_response: ChatResponse,
) -> _ReportedCostReceipt | None:
    """Remove a receipt when common structured validation exits early."""
    return chat_response.__dict__.pop(_REPORTED_COST_RECEIPT_ATTRIBUTE, None)


def _token_count(value: Any) -> Optional[int]:
    """Return a valid nonnegative xAI count while preserving omitted values."""
    return _core_token_count(value)


def _normalize_usage(raw_usage: Any) -> Optional[Usage]:
    """Normalize one independent xAI snapshot and validate cache evidence."""
    if not isinstance(raw_usage, Mapping):
        return None

    input_tokens, output_tokens, total_tokens = _usage_counter_fields(
        raw_usage,
        input_field="input_tokens",
        output_field="output_tokens",
        token_counter=_token_count,
    )
    input_details = raw_usage.get("input_tokens_details")
    if input_details is not None and not isinstance(input_details, Mapping):
        raise LLMAPIClientError(
            detail="xAI input_tokens_details must be an object",
        )
    cached_tokens = None
    if isinstance(input_details, Mapping) and "cached_tokens" in input_details:
        cached_tokens = input_details.get("cached_tokens")
        if _token_count(cached_tokens) is None:
            raise LLMAPIClientError(
                detail="xAI cached_tokens must be a non-negative integer",
            )
    if (
        total_tokens is None
        and input_tokens is not None
        and output_tokens is not None
    ):
        total_tokens = input_tokens + output_tokens
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
    )


def _cost_in_usd_ticks(raw_usage: Mapping[str, Any]) -> Optional[int]:
    """Return a valid authoritative xAI USD tick value."""
    return _token_count(raw_usage.get("cost_in_usd_ticks"))


def _reported_cost_in_usd_ticks(response: Mapping[str, Any]) -> Optional[int]:
    """Read valid authoritative ticks from a completed xAI response."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    return _cost_in_usd_ticks(usage)


def _apply_reported_cost(
    chat_response: ChatResponse,
    cost_in_usd_ticks: Optional[int],
) -> None:
    """Apply xAI's exact total after ordinary response pricing."""
    if cost_in_usd_ticks is None:
        return
    chat_response.currency = "USD"
    chat_response.cost_input = None
    chat_response.cost_output = None
    chat_response.cost_total = cost_in_usd_ticks / 10_000_000_000
