"""Provider-owned error policy for generic Anthropic Messages connections."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from ...adapters.compatible_connection import _redact_compatible_diagnostic
from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPIError,
    ProviderError,
)
from ..error_mapping import DEFAULT_HTTP_STATUS_RULES, select_error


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


def error_fields(value: Any) -> tuple[Any, Any, Any]:
    if not isinstance(value, Mapping):
        return None, None, None
    return value.get("code"), value.get("type"), value.get("message")


def safe_messages_provider_error(
    value: ProviderError,
    api_key: str | tuple[str, ...],
    formatter: Callable[[object], str] | None = None,
) -> ProviderError:
    keys = (api_key,) if isinstance(api_key, str) else api_key

    def safe(field: Any) -> Any:
        if not isinstance(field, (str, int)) or isinstance(field, bool):
            return field
        if isinstance(field, str) and not field:
            return None
        rendered = str(field)
        try:
            if _redact_compatible_diagnostic(rendered, "") != rendered:
                return None
            for key in keys:
                if key and _redact_compatible_diagnostic(rendered, key) != rendered:
                    return None
            if formatter is not None and formatter(rendered) != rendered:
                return None
            return field
        except Exception:
            return None

    return ProviderError(
        http_status=value.http_status,
        code=safe(value.code),
        error_type=safe(value.error_type),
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

    if http_status is not None:
        selector = getattr(client, "_select_provider_error", None)
        select = selector if callable(selector) else select_error
        return select(
            DEFAULT_HTTP_STATUS_RULES,
            http_status=http_status,
            detail=detail,
            provider_error=provider_error,
        )
    normalized = str(effective_type or "").lower()
    selector = getattr(client, "_select_provider_error", None)
    select = selector if callable(selector) else select_error
    return select(
        ANTHROPIC_COMPATIBLE_ERROR_RULES,
        code=(
            code
            if isinstance(code, (str, int)) and not isinstance(code, bool)
            else None
        ),
        error_type=normalized,
        detail=detail,
        provider_error=provider_error,
        fallback=LLMAPIClientError,
    )


__all__ = [
    "ANTHROPIC_COMPATIBLE_ERROR_RULES",
    "classify_messages_error",
    "error_fields",
    "safe_messages_provider_error",
]
