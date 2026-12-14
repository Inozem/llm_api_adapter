"""Z.ai-owned provider error extraction and ordered classification."""

from __future__ import annotations

from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)
from llm_api_adapter.llms.error_mapping import (
    ErrorRules,
    HTTP_429_RATE_LIMIT_RULE,
    HTTP_5XX_SERVER_ERROR_RULE,
)


ZAI_ERROR_POLICY = ErrorRules(
    built_in_rules=(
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
        HTTP_429_RATE_LIMIT_RULE,
        ErrorRule(
            LLMAPIRateLimitError,
            error_types=("rate_limit_error", "rate_limit_exceeded", "rate_limit_reached"),
        ),
        ErrorRule(LLMAPIUsageLimitError, http_statuses=(402,)),
        ErrorRule(
            LLMAPIUsageLimitError,
            error_types=(
                "insufficient_balance",
                "insufficient_quota",
                "quota_exceeded",
                "usage_limit_exceeded",
            ),
        ),
        ErrorRule(
            LLMAPITokenLimitError,
            error_types=(
                "context_length_exceeded",
                "input_too_long",
                "max_tokens_exceeded",
                "max_output_tokens_exceeded",
            ),
        ),
        ErrorRule(LLMAPITimeoutError, http_statuses=(408, 504)),
        ErrorRule(LLMAPITimeoutError, error_types=("timeout", "timeout_error")),
        HTTP_5XX_SERVER_ERROR_RULE,
        ErrorRule(
            LLMAPIServerError,
            error_types=("api_error", "internal_error", "overloaded_error"),
        ),
    ),
)


__all__ = ["ZAI_ERROR_POLICY"]
