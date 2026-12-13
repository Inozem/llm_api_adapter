"""Ordered HTTP and SSE error policy shared by the OpenAI integrations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from ..error_diagnostics import error_fields, safe_provider_error
from ..error_mapping import ErrorRules
from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)
from ...errors.openai_compatible import MALFORMED_RESPONSES_MESSAGE


OPENAI_ERROR_RULES = (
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


def completed_failed_responses_error(
    response: Any,
    *,
    api_key: str,
    formatter: Callable[[object], str] | None = None,
    error_rules: ErrorRules,
) -> LLMAPIError | None:
    """Return diagnostics for a valid generic completed failed Responses body."""
    if not isinstance(response, Mapping):
        return None
    if "object" in response and response["object"] != "response":
        return None
    if response.get("status") != "failed":
        return None
    error = response.get("error")
    if not isinstance(error, Mapping):
        return LLMAPIClientError(message=MALFORMED_RESPONSES_MESSAGE)
    code, error_type, _ = error_fields(error)
    provider_error = safe_provider_error(
        http_status=None,
        code=code,
        error_type=error_type,
        api_key=api_key,
        formatter=formatter,
    )
    return error_rules.select(
        http_status=None,
        code=code if isinstance(code, (str, int)) and not isinstance(code, bool) else None,
        error_type=error_type if isinstance(error_type, str) else None,
        detail=None,
        provider_error=provider_error,
        caller_only=True,
        fallback_message=(
            MALFORMED_RESPONSES_MESSAGE
            if error_rules.fallback is LLMAPIClientError
            else None
        ),
    )


__all__ = [
    "OPENAI_ERROR_RULES",
    "completed_failed_responses_error",
    "error_fields",
    "safe_provider_error",
]
