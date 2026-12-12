"""Ordered HTTP and SSE error policy shared by the OpenAI integrations."""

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
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
    ProviderError,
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


def safe_provider_error(
    *,
    http_status: Any = None,
    code: Any = None,
    error_type: Any = None,
    api_key: str,
    formatter: Callable[[object], str] | None = None,
) -> ProviderError:
    """Build safe scalar diagnostics using this request's credential context."""
    if not isinstance(http_status, int) or isinstance(http_status, bool):
        http_status = None
    if isinstance(code, bool) or not isinstance(code, (str, int, type(None))):
        code = None
    if not isinstance(error_type, (str, type(None))):
        error_type = None

    def is_safe(value: str) -> bool:
        try:
            credential_checked = _redact_compatible_diagnostic(value, api_key)
        except Exception:
            return False
        if credential_checked != value:
            return False
        if formatter is None:
            return True
        try:
            formatted = formatter(value)
        except Exception:
            return False
        return isinstance(formatted, str) and formatted == value

    if isinstance(code, str):
        if not is_safe(code):
            code = None
    elif isinstance(code, int):
        if not is_safe(str(code)):
            code = None
    if isinstance(error_type, str):
        if not is_safe(error_type):
            error_type = None
    return ProviderError(
        http_status=http_status,
        code=code,
        error_type=error_type,
    )


def error_fields(value: Any) -> tuple[Any, Any, Any]:
    """Return independent code, type and message fields from a provider object."""
    if not isinstance(value, Mapping):
        return None, None, None
    return value.get("code"), value.get("type"), value.get("message")


def completed_failed_responses_error(
    response: Any,
    *,
    api_key: str,
    formatter: Callable[[object], str] | None = None,
) -> LLMAPIClientError | None:
    """Return diagnostics for a valid generic completed failed Responses body."""
    if not isinstance(response, Mapping):
        return None
    if "object" in response and response["object"] != "response":
        return None
    if response.get("status") != "failed":
        return None
    error = response.get("error")
    provider_error = None
    if isinstance(error, Mapping):
        code, error_type, _ = error_fields(error)
        provider_error = safe_provider_error(
            http_status=None,
            code=code,
            error_type=error_type,
            api_key=api_key,
            formatter=formatter,
        )
    return LLMAPIClientError(
        message=MALFORMED_RESPONSES_MESSAGE,
        provider_error=provider_error,
    )


__all__ = [
    "OPENAI_ERROR_RULES",
    "completed_failed_responses_error",
    "error_fields",
    "safe_provider_error",
]
