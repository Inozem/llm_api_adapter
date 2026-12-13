"""Google Gemini's ordered HTTP and SSE error policy."""

from __future__ import annotations

from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
)
from ..base_client import LLMClientBase


GOOGLE_ERROR_RULES = LLMClientBase.error_rules.extend(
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
    built_in=True,
)


__all__ = ["GOOGLE_ERROR_RULES"]
