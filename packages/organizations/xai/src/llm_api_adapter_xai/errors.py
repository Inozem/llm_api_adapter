"""xAI-owned provider error selection rules."""

from __future__ import annotations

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


XAI_ERROR_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401, 403)),
    ErrorRule(
        LLMAPIAuthorizationError,
        error_types=(
            "authentication_error",
            "authorization_error",
            "invalid_api_key",
            "permission_denied",
        ),
    ),
    ErrorRule(
        LLMAPIAuthorizationError,
        message_substrings=(
            "api key",
            "api_key",
            "authentication",
            "authorization",
            "unauthorized",
            "invalid credentials",
        ),
    ),
    ErrorRule(LLMAPIRateLimitError, http_statuses=(429,)),
    ErrorRule(
        LLMAPIRateLimitError,
        error_types=("rate_limit_error", "rate_limit_exceeded"),
    ),
    ErrorRule(
        LLMAPITokenLimitError,
        error_types=(
            "context_length_exceeded",
            "input_too_long",
            "max_output_tokens_exceeded",
        ),
    ),
    ErrorRule(
        LLMAPIUsageLimitError,
        error_types=("insufficient_quota", "usage_limit_exceeded"),
    ),
    ErrorRule(LLMAPITimeoutError, http_statuses=(408, 504)),
    ErrorRule(LLMAPITimeoutError, error_types=("timeout", "timeout_error")),
    ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
    ErrorRule(
        LLMAPIServerError,
        error_types=("server_error", "internal_error", "overloaded_error"),
    ),
)

XAI_ERROR_FALLBACK = LLMAPIClientError


__all__ = ["XAI_ERROR_FALLBACK", "XAI_ERROR_RULES"]
