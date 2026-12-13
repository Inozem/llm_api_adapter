"""Mistral-owned provider error classification policy."""

from __future__ import annotations

from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)
from llm_api_adapter.llms.error_mapping import (
    ErrorRules,
    HTTP_429_RATE_LIMIT_RULE,
    HTTP_5XX_SERVER_ERROR_RULE,
)


# Preserve the native Mistral selector's order, including its use of ``type
# or code`` as one effective named indicator.
MISTRAL_ERROR_POLICY = ErrorRules(
    built_in_rules=(
        ErrorRule(LLMAPIAuthorizationError, http_statuses=(401, 403)),
        ErrorRule(
            LLMAPIAuthorizationError,
            error_types=(
                "authentication_error",
                "authorization_error",
                "invalid_api_key",
            ),
        ),
        HTTP_429_RATE_LIMIT_RULE,
        ErrorRule(
            LLMAPIRateLimitError,
            error_types=("rate_limit_error", "rate_limit_exceeded"),
        ),
        ErrorRule(
            LLMAPITokenLimitError,
            error_types=(
                "context_length_exceeded",
                "input_too_long",
                "max_tokens_exceeded",
            ),
        ),
        ErrorRule(
            LLMAPIUsageLimitError,
            error_types=("insufficient_quota", "usage_limit_exceeded"),
        ),
        ErrorRule(LLMAPITimeoutError, http_statuses=(408, 504)),
        ErrorRule(LLMAPITimeoutError, error_types=("timeout", "timeout_error")),
        HTTP_5XX_SERVER_ERROR_RULE,
    )
)


__all__ = ["MISTRAL_ERROR_POLICY"]
