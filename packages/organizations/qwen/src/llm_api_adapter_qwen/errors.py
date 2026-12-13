"""Provider-owned error policy for native Qwen Messages requests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
    ProviderError,
)
from llm_api_adapter.llms.anthropic_compatible.errors import (
    safe_messages_provider_error,
)
from llm_api_adapter.llms.error_mapping import (
    select_error,
)


# Keep Qwen's native aliases and priority independent of the generic Messages
# policy. Status and name alternatives are separate rules so either signal can
# select a category, while categories retain their original ordered priority.
QWEN_MESSAGES_ERROR_RULES = (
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
    """Return independent Qwen code, type and message fields."""
    if not isinstance(value, Mapping):
        return None, None, None
    return value.get("code"), value.get("type"), value.get("message") or value.get("detail")


def safe_qwen_provider_error(
    *,
    http_status: Any,
    code: Any,
    error_type: Any,
    api_key: str | tuple[str, ...],
    formatter: Callable[[object], str] | None = None,
) -> ProviderError:
    """Retain only scalar diagnostics safe under the Messages disclosure policy."""
    return safe_messages_provider_error(
        ProviderError(http_status=http_status, code=code, error_type=error_type),
        api_key,
        formatter,
    )


def classify_qwen_error(
    *,
    http_status: Any,
    code: Any,
    error_type: Any,
    matching_error_type: Any,
    detail: str,
    api_key: str | tuple[str, ...],
    formatter: Callable[[object], str] | None = None,
) -> LLMAPIError:
    """Select an SDK error with Qwen's established status/name precedence."""
    diagnostics = safe_qwen_provider_error(
        http_status=http_status,
        code=code,
        error_type=error_type,
        api_key=api_key,
        formatter=formatter,
    )
    normalized_type = (
        matching_error_type.lower()
        if isinstance(matching_error_type, str)
        else None
    )
    return select_error(
        QWEN_MESSAGES_ERROR_RULES,
        http_status=http_status if isinstance(http_status, int) else None,
        error_type=normalized_type,
        detail=detail,
        provider_error=diagnostics,
        fallback=LLMAPIClientError,
    )


__all__ = [
    "QWEN_MESSAGES_ERROR_RULES",
    "classify_qwen_error",
    "error_fields",
    "safe_qwen_provider_error",
]
