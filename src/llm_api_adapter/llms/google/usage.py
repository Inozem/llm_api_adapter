"""Google usage counter interpretation shared by completed and stream paths."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional


TokenCounter = Callable[[Any], Optional[int]]


def google_token_count(value: Any) -> Optional[int]:
    """Return a valid nonnegative Google token count, excluding booleans."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _google_base_counts(
    usage_data: Mapping[str, Any],
    token_counter: TokenCounter,
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    prompt_value = usage_data.get("promptTokenCount")
    candidate_value = usage_data.get("candidatesTokenCount")
    total_value = usage_data.get("totalTokenCount")
    input_tokens = token_counter(prompt_value)
    candidate_tokens = token_counter(candidate_value)
    total_tokens = token_counter(total_value)
    return input_tokens, candidate_tokens, total_tokens


def google_usage_has_valid_base(
    usage_data: Mapping[str, Any],
    *,
    token_counter: TokenCounter = google_token_count,
) -> bool:
    """Check whether all required reported base counters are valid."""
    return all(
        count is not None
        for count in _google_base_counts(usage_data, token_counter)
    )


def normalize_google_usage(
    usage_data: Mapping[str, Any],
    *,
    default_omitted_thoughts: bool = False,
    token_counter: TokenCounter = google_token_count,
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Normalize shared counters, qualifying omitted thoughts only when requested."""
    input_tokens, candidate_tokens, total_tokens = _google_base_counts(
        usage_data,
        token_counter,
    )

    thoughts_value = usage_data.get("thoughtsTokenCount")
    thoughts_tokens = token_counter(thoughts_value)
    if (
        default_omitted_thoughts
        and "thoughtsTokenCount" not in usage_data
        and all(
            count is not None
            for count in (input_tokens, candidate_tokens, total_tokens)
        )
        and all(
            field in usage_data
            for field in (
                "promptTokenCount",
                "candidatesTokenCount",
                "totalTokenCount",
            )
        )
    ):
        thoughts_tokens = 0

    output_tokens = (
        candidate_tokens + thoughts_tokens
        if candidate_tokens is not None and thoughts_tokens is not None
        else None
    )
    return input_tokens, output_tokens, total_tokens


__all__ = [
    "google_token_count",
    "google_usage_has_valid_base",
    "normalize_google_usage",
]
