"""Provider-neutral SDK exception selection."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from collections import defaultdict
from types import MappingProxyType
from typing import Mapping
import re
from urllib.parse import quote, urlsplit

from ..errors.error_rule import ErrorRule
from ..errors.config_errors import LLMConfigError
from ..errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    ProviderError,
)


HTTP_429_RATE_LIMIT_RULE = ErrorRule(LLMAPIRateLimitError, http_statuses=(429,))
HTTP_5XX_SERVER_ERROR_RULE = ErrorRule(
    LLMAPIServerError, http_status_ranges=((500, 599),)
)

DEFAULT_HTTP_STATUS_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401, 403)),
    HTTP_429_RATE_LIMIT_RULE,
    ErrorRule(LLMAPITimeoutError, http_statuses=(408, 504)),
    HTTP_5XX_SERVER_ERROR_RULE,
)
_URI_RE = re.compile(r"(?i)\bhttps?://[^\s<>]+")


def _overlap(left: ErrorRule, right: ErrorRule) -> dict[str, tuple[object, ...]] | None:
    """Return exact caller condition intersections when populated fields agree."""
    fields = (
        ("http_statuses", left.http_statuses, right.http_statuses),
        ("codes", left.codes, right.codes),
        ("error_types", left.error_types, right.error_types),
    )
    populated_left = {name for name, a, _ in fields if a}
    populated_right = {name for name, _, b in fields if b}
    if populated_left != populated_right:
        return None
    shared: dict[str, tuple[object, ...]] = {}
    for name, first, second in fields:
        if not first:
            continue
        common = {
            value for value in first
            if any(type(value) is type(other) and value == other for other in second)
        }
        if not common:
            return None
        shared[name] = tuple(sorted(common, key=repr))
    return shared


@dataclass(frozen=True, init=False)
class ErrorRules:
    """Immutable ordered policy with caller rules and compiled indexes."""

    rules: tuple[ErrorRule, ...]
    caller_rules: tuple[ErrorRule, ...]
    fallback: type[LLMAPIError]
    _status_index: Mapping[int, tuple[int, ...]]
    _code_index: Mapping[tuple[type, str | int], tuple[int, ...]]
    _type_index: Mapping[str, tuple[int, ...]]
    _broad: tuple[int, ...]

    @staticmethod
    def redact(text: object, *, api_key: str) -> str:
        """Redact credential-bearing URLs and one request's API key."""
        def redact_url(match: re.Match[str]) -> str:
            original = match.group(0)
            token = original.rstrip(".,;:!?)]")
            suffix = original[len(token):]
            try:
                parsed = urlsplit(token)
                if (
                    parsed.username is not None
                    or parsed.password is not None
                    or "?" in token
                    or "#" in token
                ):
                    return "[redacted URL]" + suffix
            except ValueError:
                return "[redacted URL]" + suffix
            return original
        result = _URI_RE.sub(redact_url, str(text))
        encoded_key = quote(api_key, safe="")
        if "%" in encoded_key:
            pieces = re.split(r"(%[0-9A-Fa-f]{2})", encoded_key)
            pattern = "".join(
                "%"
                + "".join(
                    f"[{char.lower()}{char.upper()}]"
                    if char.lower() in "abcdef"
                    else char
                    for char in piece[1:]
                )
                if piece.startswith("%")
                else re.escape(piece)
                for piece in pieces
            )
            result = re.sub(pattern, "[redacted]", result)
        return result.replace(api_key, "[redacted]") if api_key else result

    def __init__(
        self,
        caller_rules: Sequence[ErrorRule] | None = (),
        built_in_rules: Iterable[ErrorRule] = (),
        fallback: type[LLMAPIError] = LLMAPIClientError,
    ) -> None:
        callers = self.snapshot_rules(caller_rules)
        builtins = tuple(built_in_rules)
        self._initialize(callers, builtins, fallback)

    @staticmethod
    def snapshot_rules(values: Sequence[ErrorRule] | None) -> tuple[ErrorRule, ...]:
        if values is None:
            return ()
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise LLMConfigError(message="error_rules must be a sequence of ErrorRule values")
        group = tuple(values)
        _validate_caller_group(group)
        return group

    @classmethod
    def _from_parts(
        cls,
        callers: tuple[ErrorRule, ...],
        builtins: tuple[ErrorRule, ...],
        fallback: type[LLMAPIError],
    ) -> ErrorRules:
        instance = object.__new__(cls)
        instance._initialize(callers, builtins, fallback)
        return instance

    def _initialize(
        self,
        callers: tuple[ErrorRule, ...],
        builtins: tuple[ErrorRule, ...],
        fallback: type[LLMAPIError],
    ) -> None:
        if any(not isinstance(rule, ErrorRule) for rule in builtins):
            raise TypeError("built_in_rules must contain only ErrorRule values")
        if not isinstance(fallback, type) or not issubclass(fallback, LLMAPIError):
            raise TypeError("fallback must be an LLMAPIError subclass")
        rules = callers + builtins
        status, code, error_type = defaultdict(list), defaultdict(list), defaultdict(list)
        broad = []
        for pos, rule in enumerate(rules):
            indexed = False
            for value in rule.http_statuses:
                status[value].append(pos)
                indexed = True
            for value in rule.codes:
                code[(type(value), value)].append(pos)
                indexed = True
            for value in rule.error_types:
                error_type[value].append(pos)
                indexed = True
            if not indexed or rule.http_status_ranges or rule.message_substrings:
                broad.append(pos)
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "caller_rules", callers)
        object.__setattr__(self, "fallback", fallback)
        object.__setattr__(self, "_status_index", MappingProxyType({k: tuple(v) for k, v in status.items()}))
        object.__setattr__(self, "_code_index", MappingProxyType({k: tuple(v) for k, v in code.items()}))
        object.__setattr__(self, "_type_index", MappingProxyType({k: tuple(v) for k, v in error_type.items()}))
        object.__setattr__(self, "_broad", tuple(broad))

    def __reduce__(self):
        return (
            type(self)._from_parts,
            (self.caller_rules, self.rules[len(self.caller_rules):], self.fallback),
        )

    def select(
        self,
        *,
        http_status: int | None = None,
        code: str | int | None = None,
        error_type: str | None = None,
        matching_message: str | None = None,
        built_in_error_type: str | None = None,
        detail: str | None = None,
        provider_error: ProviderError | None = None,
        fallback: type[LLMAPIError] | None = None,
        caller_only: bool = False,
        fallback_message: str | None = None,
    ) -> LLMAPIError:
        candidates = set(self._broad)
        if isinstance(http_status, int) and not isinstance(http_status, bool):
            candidates.update(self._status_index.get(http_status, ()))
        if isinstance(code, (str, int)) and not isinstance(code, bool):
            candidates.update(self._code_index.get((type(code), code), ()))
        for value in (error_type, built_in_error_type):
            if isinstance(value, str):
                candidates.update(self._type_index.get(value, ()))
        caller_count = len(self.caller_rules)
        if caller_only:
            candidates = {position for position in candidates if position < caller_count}
        return _select_indexed(
            ((position, self.rules[position]) for position in sorted(candidates)),
            raw_type_prefix=caller_count,
            http_status=http_status, code=code, error_type=error_type,
            built_in_error_type=built_in_error_type, matching_message=matching_message,
            detail=detail, provider_error=provider_error,
            fallback=self.fallback if fallback is None else fallback,
            fallback_message=fallback_message,
        )

    def extend(
        self,
        *rules: ErrorRule,
        fallback: type[LLMAPIError] | None = None,
        built_in: bool = False,
    ) -> ErrorRules:
        """Prepend caller rules, or insert provider rules before inherited built-ins."""
        if built_in:
            existing_builtins = self.rules[len(self.caller_rules):]
            return type(self)._from_parts(
                self.caller_rules,
                rules + existing_builtins,
                self.fallback if fallback is None else fallback,
            )
        _validate_caller_group(rules)
        return self._extend_validated(rules, fallback=fallback)

    def _extend_validated(
        self, group: tuple[ErrorRule, ...], *, fallback: type[LLMAPIError] | None = None
    ) -> ErrorRules:
        return type(self)._from_parts(
            group + self.caller_rules,
            self.rules[len(self.caller_rules):],
            self.fallback if fallback is None else fallback,
        )


def _validate_caller_group(callers: tuple[ErrorRule, ...]) -> None:
    if any(not isinstance(rule, ErrorRule) for rule in callers):
        raise LLMConfigError(message="error_rules must contain only ErrorRule values")
    if any(rule.http_status_ranges or rule.message_substrings for rule in callers):
        raise LLMConfigError(
            message=(
                "Caller error rules support only exact http_statuses, codes, "
                "and error_types conditions"
            )
        )
    for i, first in enumerate(callers):
        for j in range(i + 1, len(callers)):
            shared = _overlap(first, callers[j])
            if shared:
                raise LLMConfigError(
                    message=(
                        f"Conflicting caller error rules {i + 1} "
                        f"({first.exception.__name__}) and {j + 1} "
                        f"({callers[j].exception.__name__}); overlapping "
                        f"conditions: {shared}"
                    )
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
    return _select_indexed(
        enumerate(rules),
        raw_type_prefix=0,
        http_status=http_status,
        code=code,
        error_type=error_type,
        built_in_error_type=None,
        matching_message=matching_message,
        detail=detail,
        provider_error=provider_error,
        fallback=fallback,
    )


def _select_indexed(
    candidates: Iterable[tuple[int, ErrorRule]],
    *,
    raw_type_prefix: int,
    http_status: int | None,
    code: str | int | None,
    error_type: str | None,
    built_in_error_type: str | None,
    matching_message: str | None,
    detail: str | None,
    provider_error: ProviderError | None,
    fallback: type[LLMAPIError],
    fallback_message: str | None = None,
) -> LLMAPIError:
    if not isinstance(fallback, type) or not issubclass(fallback, LLMAPIError):
        raise TypeError("fallback must be an LLMAPIError subclass")
    for position, rule in candidates:
        if not isinstance(rule, ErrorRule):
            raise TypeError("rules must contain ErrorRule values")
        match_type = (
            error_type
            if position < raw_type_prefix or built_in_error_type is None
            else built_in_error_type
        )
        if rule.matches(
            http_status=http_status,
            code=code,
            error_type=match_type,
            matching_message=matching_message,
        ):
            kwargs = {"detail": detail, "provider_error": provider_error}
            if rule.message is not None:
                kwargs["message"] = rule.message
            return rule.exception(**kwargs)
    kwargs = {"detail": detail, "provider_error": provider_error}
    if fallback_message is not None:
        kwargs["message"] = fallback_message
    return fallback(**kwargs)


__all__ = ["DEFAULT_HTTP_STATUS_RULES", "ErrorRules", "select_error"]
