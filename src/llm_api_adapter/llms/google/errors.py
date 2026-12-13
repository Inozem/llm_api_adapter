"""Google Gemini's ordered HTTP and SSE error policy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...adapters.compatible_connection import _redact_compatible_diagnostic
from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    ProviderError,
)


GOOGLE_ERROR_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401, 403)),
    ErrorRule(LLMAPIAuthorizationError, error_types=("PERMISSION_DENIED",)),
    ErrorRule(
        LLMAPIAuthorizationError,
        message_substrings=(
            "api key not valid",
            "api key invalid",
            "api key not found",
            "invalid api key",
        ),
    ),
    ErrorRule(LLMAPIRateLimitError, http_statuses=(429,)),
    ErrorRule(LLMAPIRateLimitError, error_types=("RESOURCE_EXHAUSTED",)),
    ErrorRule(LLMAPITimeoutError, error_types=("DEADLINE_EXCEEDED",)),
    ErrorRule(LLMAPIClientError, http_status_ranges=((400, 499),)),
    ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
    ErrorRule(LLMAPIServerError, error_types=("INTERNAL", "UNAVAILABLE")),
)


def error_fields(value: Any) -> tuple[Any, Any, Any]:
    """Return independent code, named status and message fields."""
    if not isinstance(value, Mapping):
        return None, None, None
    return value.get("code"), value.get("status"), value.get("message")


def safe_google_provider_error(
    *,
    http_status: Any,
    code: Any,
    error_type: Any,
    api_key: str | tuple[str, ...],
) -> ProviderError:
    """Keep only valid scalar diagnostics that do not expose this request key."""
    if not isinstance(http_status, int) or isinstance(http_status, bool):
        http_status = None
    if isinstance(code, bool) or not isinstance(code, (str, int, type(None))):
        code = None
    if not isinstance(error_type, (str, type(None))):
        error_type = None

    keys = (api_key,) if isinstance(api_key, str) else api_key

    def safe(value: str | int | None) -> str | int | None:
        if isinstance(value, str) and not value:
            return None
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            rendered = str(value)
            try:
                if _redact_compatible_diagnostic(rendered, "") != rendered:
                    return None
                for key in keys:
                    if key and _redact_compatible_diagnostic(rendered, key) != rendered:
                        return None
            except Exception:
                return None
        return value

    return ProviderError(
        http_status=http_status,
        code=safe(code),
        error_type=safe(error_type),
    )


__all__ = ["GOOGLE_ERROR_RULES", "error_fields", "safe_google_provider_error"]
