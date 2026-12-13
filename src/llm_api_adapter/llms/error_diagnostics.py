"""Shared extraction and safe diagnostics for provider failures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from ..errors.llm_api_error import ProviderError
from .error_mapping import ErrorRules


def error_fields(value: Any, *, type_field: str = "type") -> tuple[Any, Any, Any]:
    """Return independent code, type and message fields from a provider object."""
    if not isinstance(value, Mapping):
        return None, None, None
    return value.get("code"), value.get(type_field), value.get("message")


def safe_provider_error(
    *, http_status: Any = None, code: Any = None, error_type: Any = None,
    api_key: str | tuple[str, ...], formatter: Callable[[object], str] | None = None,
) -> ProviderError:
    """Build safe scalar diagnostics using only the supplied request key."""
    if not isinstance(http_status, int) or isinstance(http_status, bool):
        http_status = None
    if isinstance(code, bool) or not isinstance(code, (str, int, type(None))):
        code = None
    if not isinstance(error_type, (str, type(None))):
        error_type = None

    def is_safe(value: str) -> bool:
        try:
            keys = (api_key,) if isinstance(api_key, str) else tuple(api_key)
            if not keys:
                keys = ("",)
            redacted = any(
                ErrorRules.redact(value, api_key=key) != value for key in keys
            )
        except Exception:
            return False
        if redacted:
            return False
        if formatter is None:
            return True
        try:
            formatted = formatter(value)
        except Exception:
            return False
        return isinstance(formatted, str) and formatted == value

    if isinstance(code, (str, int)) and not is_safe(str(code)):
        code = None
    if isinstance(error_type, str) and not is_safe(error_type):
        error_type = None
    return ProviderError(http_status=http_status, code=code, error_type=error_type)


__all__ = ["error_fields", "safe_provider_error"]
