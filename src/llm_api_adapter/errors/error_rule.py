"""Immutable rules for selecting SDK errors from provider failures."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeVar


T = TypeVar("T")


def _snapshot(values: Iterable[T] | None, name: str) -> tuple[T, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of values")
    try:
        return tuple(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of values") from exc


@dataclass(frozen=True)
class ErrorRule:
    """An ordered set of conjunctive conditions for one SDK exception.

    Alternatives within one condition are ORed; populated condition fields
    are ANDed. Matching fields are intentionally independent of ``detail``
    and safe ``ProviderError`` diagnostics.
    """

    exception: type[llm_api_error.LLMAPIError]
    http_statuses: tuple[int, ...] = ()
    http_status_ranges: tuple[tuple[int, int], ...] = ()
    codes: tuple[str | int, ...] = ()
    error_types: tuple[str, ...] = ()
    message_substrings: tuple[str, ...] = ()
    message: str | None = None

    def __post_init__(self) -> None:
        from .llm_api_error import LLMAPIError

        if not isinstance(self.exception, type) or not issubclass(
            self.exception, LLMAPIError
        ):
            raise TypeError("exception must be an LLMAPIError subclass")
        for name in (
            "http_statuses",
            "http_status_ranges",
            "codes",
            "error_types",
            "message_substrings",
        ):
            object.__setattr__(self, name, _snapshot(getattr(self, name), name))
        if not any(
            (
                self.http_statuses,
                self.http_status_ranges,
                self.codes,
                self.error_types,
                self.message_substrings,
            )
        ):
            raise ValueError("an error rule must have at least one condition")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in self.http_statuses):
            raise TypeError("http_statuses must contain integers")
        for bounds in self.http_status_ranges:
            if (
                not isinstance(bounds, tuple)
                or len(bounds) != 2
                or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in bounds
                )
            ):
                raise TypeError("http_status_ranges must contain (minimum, maximum) integer pairs")
            if bounds[0] > bounds[1]:
                raise ValueError("HTTP status range minimum must not exceed maximum")
        if any(isinstance(value, bool) or not isinstance(value, (str, int)) for value in self.codes):
            raise TypeError("codes must contain strings or integers")
        if any(not isinstance(value, str) for value in (*self.error_types, *self.message_substrings)):
            raise TypeError("error_types and message_substrings must contain strings")
        if self.message is not None and not isinstance(self.message, str):
            raise TypeError("message must be a string or None")

    def matches(
        self,
        *,
        http_status: int | None = None,
        code: str | int | None = None,
        error_type: str | None = None,
        matching_message: str | None = None,
    ) -> bool:
        """Return whether all populated conditions match the supplied signals."""
        if self.http_statuses or self.http_status_ranges:
            if not isinstance(http_status, int) or isinstance(http_status, bool):
                return False
            exact_match = http_status in self.http_statuses
            range_match = any(
                low <= http_status <= high
                for low, high in self.http_status_ranges
            )
            if not (exact_match or range_match):
                return False
        if self.codes and not any(
            type(code) is type(candidate) and code == candidate
            for candidate in self.codes
        ):
            return False
        if self.error_types and error_type not in self.error_types:
            return False
        if self.message_substrings and (
            matching_message is None
            or not any(part in matching_message for part in self.message_substrings)
        ):
            return False
        return True


__all__ = ["ErrorRule"]

# Resolve the qualified annotation after ErrorRule exists. This ordering works
# both when this module or llm_api_error is imported first.
from importlib import import_module as _import_module

llm_api_error = _import_module(".llm_api_error", __package__)
