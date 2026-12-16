"""Compiled OpenAI-compatible adapter error policy."""

from ..base_adapter import LLMAdapterBase
from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)

OPENAI_COMPATIBLE_BUILTIN_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401,)),
    ErrorRule(LLMAPIRateLimitError, http_statuses=(429,)),
    ErrorRule(
        LLMAPIAuthorizationError,
        error_types=(
            "InvalidAuthenticationError",
            "AuthenticationError",
            "invalid_api_key",
            "authentication_error",
        ),
    ),
    ErrorRule(LLMAPIRateLimitError, error_types=("RateLimitError", "rate_limit_exceeded")),
    ErrorRule(
        LLMAPITokenLimitError,
        error_types=("MaxTokensExceededError", "TokenLimitError"),
    ),
    ErrorRule(LLMAPIUsageLimitError, error_types=("UsageLimitError", "QuotaExceededError")),
    ErrorRule(
        LLMAPIServerError,
        error_types=(
            "InternalServerError",
            "ServiceUnavailableError",
            "server_error",
            "internal_error",
            "overloaded_error",
        ),
    ),
    ErrorRule(LLMAPITimeoutError, error_types=("TimeoutError", "timeout")),
    ErrorRule(LLMAPIClientError, http_status_ranges=((400, 499),)),
    ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
)

OPENAI_COMPATIBLE_ERROR_RULES = LLMAdapterBase.error_rules.extend(
    *OPENAI_COMPATIBLE_BUILTIN_RULES, built_in=True
)


__all__ = ["OPENAI_COMPATIBLE_BUILTIN_RULES", "OPENAI_COMPATIBLE_ERROR_RULES"]
