"""Provider-owned error policy for generic Anthropic Messages connections."""

from __future__ import annotations

from typing import Any, Callable

from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPIError,
    ProviderError,
)
from ..error_mapping import (
    DEFAULT_HTTP_STATUS_RULES,
    ErrorRules,
)
from ..error_diagnostics import safe_provider_error


_HTTP_AUTH_RULE, HTTP_429_RATE_LIMIT_RULE, _, HTTP_5XX_SERVER_ERROR_RULE = DEFAULT_HTTP_STATUS_RULES

# Reuse the standard status objects; 5xx comes last so an HTTP 500
# timeout_error can take priority over the generic server classification.
MESSAGES_ERROR_RULES = (
    _HTTP_AUTH_RULE,
    HTTP_429_RATE_LIMIT_RULE,
    ErrorRule(LLMAPITimeoutError, http_statuses=(504,)),
    ErrorRule(LLMAPITimeoutError, error_types=("timeout_error",)),
    ErrorRule(
        LLMAPIAuthorizationError,
        error_types=("authentication_error", "permission_error"),
    ),
    ErrorRule(LLMAPIRateLimitError, error_types=("rate_limit_error",)),
    ErrorRule(LLMAPIServerError, error_types=("api_error", "overloaded_error")),
    HTTP_5XX_SERVER_ERROR_RULE,
)

_ANTHROPIC_COMPATIBLE_ALIAS_RULES = (
    ErrorRule(LLMAPIAuthorizationError, error_types=("invalid_api_key",)),
    ErrorRule(LLMAPIRateLimitError, error_types=("rate_limit_exceeded",)),
    ErrorRule(LLMAPIServerError, error_types=("server_error", "internal_error")),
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
    """Apply Messages caller rules, then status and canonical type policy."""
    provider_error = safe_messages_provider_error(
        ProviderError(http_status=http_status, code=code, error_type=error_type),
        api_key,
        getattr(client, "_format_diagnostic", None),
    )
    effective_type = error_type if matching_error_type is None else matching_error_type
    detail = client._safe_detail(effective_type, message, fallback_detail)

    built_in_type = ""
    if http_status is not None:
        if error_type == "timeout_error":
            built_in_type = "timeout_error"
    else:
        normalized_type = str(error_type or "").lower()
        normalized_effective = str(effective_type or "").lower()
        if normalized_type == "timeout_error" or normalized_effective != "timeout_error":
            built_in_type = normalized_effective

    return client.error_rules.select(
        http_status=http_status,
        code=(
            code
            if isinstance(code, (str, int)) and not isinstance(code, bool)
            else None
        ),
        error_type=error_type,
        built_in_error_type=built_in_type,
        detail=detail,
        provider_error=provider_error,
    )


ANTHROPIC_COMPATIBLE_ERROR_POLICY = ErrorRules(
    built_in_rules=(
        (ErrorRule(LLMAPITimeoutError, http_statuses=(408,)),)
        + MESSAGES_ERROR_RULES
        + _ANTHROPIC_COMPATIBLE_ALIAS_RULES
    ),
)


__all__ = [
    "ANTHROPIC_COMPATIBLE_ERROR_POLICY",
    "MESSAGES_ERROR_RULES",
    "classify_messages_error",
    "safe_messages_provider_error",
]
