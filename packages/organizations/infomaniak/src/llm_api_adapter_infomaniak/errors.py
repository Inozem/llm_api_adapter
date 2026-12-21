"""Infomaniak-owned error rules and product diagnostic formatting."""

from __future__ import annotations

import re

from llm_api_adapter.adapters.openai_compatible.errors import (
    OPENAI_COMPATIBLE_ERROR_RULES,
)
from llm_api_adapter.errors import LLMAPIAuthorizationError
from llm_api_adapter.llms.error_mapping import ErrorRules


INFOMANIAK_ERROR_POLICY = OPENAI_COMPATIBLE_ERROR_RULES.extend(
    LLMAPIAuthorizationError.rule(http_statuses=(403,)), built_in=True
)

_PRODUCT_PATH = re.compile(r"(?:https://api\.infomaniak\.com)?/2/ai/[^/\s]+")


def format_diagnostic(text: object, *, api_key: str) -> str:
    redacted = ErrorRules.redact(text, api_key=api_key)
    return _PRODUCT_PATH.sub("/2/ai/[REDACTED]", redacted)
