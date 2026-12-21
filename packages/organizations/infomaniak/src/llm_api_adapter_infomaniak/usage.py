"""Infomaniak-specific checks for reported usage and pricing."""

from __future__ import annotations

from llm_api_adapter.models.responses.chat_response import Usage


def clear_inconsistent_total(usage: Usage | None) -> bool:
    """Drop only a reported aggregate below its known token components."""
    if usage is None or usage.total_tokens is None:
        return False
    known_components = [
        count for count in (usage.input_tokens, usage.output_tokens)
        if count is not None
    ]
    if sum(known_components) > usage.total_tokens:
        usage.total_tokens = None
        return True
    return False


def has_missing_cache_read(usage: Usage | None) -> bool:
    """Return whether positive input usage lacks cache-read evidence."""
    return (
        usage is not None
        and usage.input_tokens is not None
        and usage.input_tokens > 0
        and usage.cached_tokens is None
    )


__all__ = ["clear_inconsistent_total", "has_missing_cache_read"]
