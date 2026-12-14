"""Error diagnostics and failed Responses handling for OpenAI integrations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from ..error_diagnostics import (
    error_fields as _error_fields,
    safe_provider_error as _safe_provider_error,
)
from ..error_mapping import ErrorRules
from ...errors.llm_api_error import LLMAPIClientError, LLMAPIError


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
    malformed_response_message = (
        "The compatible server returned a malformed Responses response."
    )
    error = response.get("error")
    if not isinstance(error, Mapping):
        return LLMAPIClientError(message=malformed_response_message)
    code, error_type, _ = _error_fields(error)
    provider_error = _safe_provider_error(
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
            malformed_response_message
            if error_rules.fallback is LLMAPIClientError
            else None
        ),
    )


__all__ = ["completed_failed_responses_error"]
