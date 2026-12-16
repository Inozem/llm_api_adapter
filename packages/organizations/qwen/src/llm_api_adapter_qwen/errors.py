"""Provider-owned error policy for native Qwen Messages requests."""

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


# Preserve Qwen's native priority and aliases while keeping this policy out of
# directly constructed clients. Status and named conditions remain separate.
_QWEN_NATIVE_ERROR_RULES = (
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
    HTTP_429_RATE_LIMIT_RULE,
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
    HTTP_5XX_SERVER_ERROR_RULE,
)

QWEN_MESSAGES_ERROR_POLICY = ErrorRules(built_in_rules=_QWEN_NATIVE_ERROR_RULES)


__all__ = ["QWEN_MESSAGES_ERROR_POLICY"]
