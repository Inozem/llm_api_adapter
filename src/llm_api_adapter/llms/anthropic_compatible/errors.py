"""Provider-owned error policy for generic Anthropic Messages connections."""

from __future__ import annotations

from typing import Any, Callable

from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPIError,
    ProviderError,
)
from ..error_mapping import DEFAULT_HTTP_STATUS_RULES, ErrorRules
from ..error_diagnostics import safe_provider_error


ANTHROPIC_COMPATIBLE_ERROR_RULES = (
    ErrorRule(
        LLMAPIAuthorizationError,
        error_types=("authentication_error", "permission_error", "invalid_api_key"),
    ),
    ErrorRule(
        LLMAPIRateLimitError,
        error_types=("rate_limit_error", "rate_limit_exceeded"),
    ),
    ErrorRule(
        LLMAPIServerError,
        error_types=("api_error", "overloaded_error", "server_error", "internal_error"),
    ),
)


def safe_messages_provider_error(
    value: ProviderError,
    api_key: str | tuple[str, ...],
    formatter: Callable[[object], str] | None = None,
) -> ProviderError:
    return safe_provider_error(
        http_status=value.http_status,
        code=value.code if value.code != "" else None,
        error_type=value.error_type if value.error_type != "" else None,
        api_key=api_key,
        formatter=formatter,
    )


def classify_messages_error(
    client: Any,
    *,
    http_status: int | None,
    code: Any,
    error_type: Any,
    message: Any,
    matching_error_type: Any = None,
    api_key: str | tuple[str, ...],
    fallback_detail: Any = None,
) -> LLMAPIError:
    """Apply status-first HTTP policy, then normalized Messages names."""
    provider_error = safe_messages_provider_error(
        ProviderError(http_status=http_status, code=code, error_type=error_type),
        api_key,
        getattr(client, "_format_diagnostic", None),
    )
    effective_type = error_type if matching_error_type is None else matching_error_type
    detail = client._safe_detail(effective_type, message, fallback_detail)

    # Generic Messages uses status-only built-ins whenever HTTP supplied one.
    # The caller policy still sees the original independent code and type.
    return client.error_rules.select(
        http_status=http_status,
        code=(
            code
            if isinstance(code, (str, int)) and not isinstance(code, bool)
            else None
        ),
        error_type=error_type,
        built_in_error_type=(
            "" if http_status is not None else str(effective_type or "").lower()
        ),
        detail=detail,
        provider_error=provider_error,
    )


ANTHROPIC_COMPATIBLE_ERROR_POLICY = ErrorRules(
    built_in_rules=DEFAULT_HTTP_STATUS_RULES + ANTHROPIC_COMPATIBLE_ERROR_RULES,
)


__all__ = [
    "ANTHROPIC_COMPATIBLE_ERROR_RULES",
    "ANTHROPIC_COMPATIBLE_ERROR_POLICY",
    "classify_messages_error",
    "safe_messages_provider_error",
]
