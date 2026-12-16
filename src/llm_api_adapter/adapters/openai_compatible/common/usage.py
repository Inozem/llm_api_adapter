"""Shared token usage primitives for OpenAI-compatible protocols."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Optional

from ....models.responses.chat_response import ChatResponse, Usage


def _token_count(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _usage_counter_fields(
    raw_usage: Mapping[str, Any],
    *,
    input_field: str,
    output_field: str,
    token_counter: Callable[[Any], Optional[int]],
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Extract validated base counters while leaving cache policy to callers."""
    return (
        token_counter(raw_usage.get(input_field)),
        token_counter(raw_usage.get(output_field)),
        token_counter(raw_usage.get("total_tokens")),
    )


def _usage_details_field(input_field: str) -> str:
    """Select the OpenAI cache details key for either supported usage shape."""
    if input_field == "input_tokens":
        return "input_tokens_details"
    return "prompt_tokens_details"


def _cache_token_counts(
    raw_usage: Any,
    *,
    details_field: str,
) -> tuple[Optional[int], Optional[int]]:
    if not isinstance(raw_usage, Mapping):
        return None, None
    details = raw_usage.get(details_field)
    if not isinstance(details, Mapping):
        return None, None
    return (
        _token_count(details.get("cached_tokens")),
        _token_count(details.get("cache_write_tokens")),
    )


def _apply_cache_usage(
    chat_response: ChatResponse,
    response: Mapping[str, Any],
    *,
    details_field: str,
) -> ChatResponse:
    if chat_response.usage is not None:
        (
            chat_response.usage.cached_tokens,
            chat_response.usage.cache_write_tokens,
        ) = _cache_token_counts(
            response.get("usage"),
            details_field=details_field,
        )
    return chat_response


def _normalize_openai_stream_usage(
    raw_usage: Any,
    *,
    input_field: str,
    output_field: str,
    token_counter: Callable[[Any], Optional[int]] = _token_count,
) -> Optional[Usage]:
    """Normalize reported OpenAI-style stream usage without estimating values."""
    if not isinstance(raw_usage, Mapping):
        return None

    input_tokens, output_tokens, total_tokens = _usage_counter_fields(
        raw_usage,
        input_field=input_field,
        output_field=output_field,
        token_counter=token_counter,
    )
    details_field = _usage_details_field(input_field)
    cached_tokens, cache_write_tokens = _cache_token_counts(
        raw_usage,
        details_field=details_field,
    )
    if all(
        value is None
        for value in (
            input_tokens,
            output_tokens,
            total_tokens,
            cached_tokens,
            cache_write_tokens,
        )
    ):
        return None

    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
    )
