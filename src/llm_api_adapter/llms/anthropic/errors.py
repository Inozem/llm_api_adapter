"""Native Anthropic provider-error policy."""

from __future__ import annotations

from ...errors.error_rule import ErrorRule
from ...errors.llm_api_error import LLMAPIClientError
from ..anthropic_compatible.errors import MESSAGES_ERROR_RULES
from ..error_mapping import ErrorRules


# Keep legacy aliases exact and case-sensitive; normalization is limited to
# built-in matching and never changes caller rules or diagnostics.
_ANTHROPIC_BUILTIN_TYPE_ALIASES = {
    "AuthenticationError": "authentication_error",
    "PermissionError": "permission_error",
    "RateLimitError": "rate_limit_error",
    "APIError": "api_error",
    "OverloadedError": "overloaded_error",
}

ANTHROPIC_ERROR_POLICY = ErrorRules(
    built_in_rules=(
        *MESSAGES_ERROR_RULES,
        ErrorRule(LLMAPIClientError, http_status_ranges=((400, 499),)),
    ),
)


def normalize_anthropic_builtin_type(value: object) -> str | None:
    """Normalize canonical built-ins; map only the old exact native aliases."""
    if not isinstance(value, str):
        return None
    return _ANTHROPIC_BUILTIN_TYPE_ALIASES.get(value, value)

__all__ = [
    "ANTHROPIC_ERROR_POLICY",
    "normalize_anthropic_builtin_type",
]
