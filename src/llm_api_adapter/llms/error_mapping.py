"""Provider-neutral SDK exception selection."""

from __future__ import annotations

from collections.abc import Iterable

from ..errors.error_rule import ErrorRule
from ..errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    ProviderError,
)


DEFAULT_HTTP_STATUS_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401, 403)),
    ErrorRule(LLMAPIRateLimitError, http_statuses=(429,)),
    ErrorRule(LLMAPITimeoutError, http_statuses=(408, 504)),
    ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
)


def select_error(
    rules: Iterable[ErrorRule],
    *,
    http_status: int | None = None,
    code: str | int | None = None,
    error_type: str | None = None,
    matching_message: str | None = None,
    detail: str | None = None,
    provider_error: ProviderError | None = None,
    fallback: type[LLMAPIError] = LLMAPIClientError,
) -> LLMAPIError:
    """Return the first rule exception, or the configured route fallback.

    ``http_status``, ``code``, ``error_type`` and ``matching_message`` are
    original classification inputs. Public detail and safe diagnostics are
    only attached to the resulting exception and never used for matching.
    """
    if not isinstance(fallback, type) or not issubclass(fallback, LLMAPIError):
        raise TypeError("fallback must be an LLMAPIError subclass")
    for rule in rules:
        if not isinstance(rule, ErrorRule):
            raise TypeError("rules must contain ErrorRule values")
        if rule.matches(
            http_status=http_status,
            code=code,
            error_type=error_type,
            matching_message=matching_message,
        ):
            kwargs = {"detail": detail, "provider_error": provider_error}
            if rule.message is not None:
                kwargs["message"] = rule.message
            return rule.exception(**kwargs)
    kwargs = {"detail": detail, "provider_error": provider_error}
    return fallback(**kwargs)


__all__ = ["DEFAULT_HTTP_STATUS_RULES", "select_error"]
