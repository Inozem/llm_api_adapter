"""Kimi-owned provider error extraction and ordered classification."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)

KIMI_ERROR_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401, 403)),
    ErrorRule(
        LLMAPIAuthorizationError,
        error_types=(
            "authentication_error",
            "authorization_error",
            "invalid_api_key",
            "invalid_authentication_error",
            "permission_denied",
        ),
    ),
    ErrorRule(LLMAPIRateLimitError, http_statuses=(429,)),
    ErrorRule(
        LLMAPIRateLimitError,
        error_types=("rate_limit_error", "rate_limit_exceeded"),
    ),
    ErrorRule(LLMAPITimeoutError, http_statuses=(408, 504)),
    ErrorRule(LLMAPITimeoutError, error_types=("timeout", "timeout_error")),
    ErrorRule(
        LLMAPITokenLimitError,
        error_types=(
            "context_length_exceeded",
            "input_too_long",
            "max_tokens_exceeded",
            "max_output_tokens_exceeded",
        ),
    ),
    ErrorRule(
        LLMAPIUsageLimitError,
        error_types=("insufficient_quota", "quota_exceeded", "usage_limit_exceeded"),
    ),
    ErrorRule(
        LLMAPIServerError,
        error_types=("api_error", "internal_error", "overloaded_error"),
    ),
    ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
)


def error_fields(value: Any) -> tuple[Any, Any, Any]:
    """Extract independent Kimi code, type and message fields."""
    if not isinstance(value, Mapping):
        return None, None, None
    return (
        value.get("code"),
        value.get("type"),
        value.get("message") or value.get("detail"),
    )


__all__ = [
    "KIMI_ERROR_RULES",
    "error_fields",
]
