"""Native Claude provider-error policy."""

from __future__ import annotations

from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
)
from ..error_mapping import ErrorRules


# Keep the historical strings exact and case-sensitive. HTTP status 401/429
# keeps priority; token-related names intentionally have no special rule.
CLAUDE_ERROR_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401,)),
    ErrorRule(LLMAPIRateLimitError, http_statuses=(429,)),
    ErrorRule(
        LLMAPIAuthorizationError,
        error_types=(
            "AuthenticationError", "PermissionError",
            "authentication_error", "permission_error",
        ),
    ),
    ErrorRule(
        LLMAPIRateLimitError,
        error_types=("RateLimitError", "rate_limit_error"),
    ),
    ErrorRule(
        LLMAPIServerError,
        error_types=("APIError", "OverloadedError", "api_error", "overloaded_error"),
    ),
    ErrorRule(LLMAPIClientError, http_status_ranges=((400, 499),)),
    ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
)


CLAUDE_ERROR_POLICY = ErrorRules(
    built_in_rules=CLAUDE_ERROR_RULES,
)

__all__ = ["CLAUDE_ERROR_POLICY", "CLAUDE_ERROR_RULES"]
