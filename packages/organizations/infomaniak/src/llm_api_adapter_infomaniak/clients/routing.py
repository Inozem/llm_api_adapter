"""Product-scoped Infomaniak API routing helpers."""

from decimal import Decimal
import re

from llm_api_adapter.errors import LLMConfigError
from llm_api_adapter.llms.error_mapping import ErrorRules

_INVALID_PRODUCT_ID = "product_id must be a positive integer or ASCII decimal string."
_PRODUCT_PATH = re.compile(r"(?:https://api\.infomaniak\.com)?/2/ai/[^/\s]+")


def format_product_diagnostic(text: object, *, api_key: str) -> str:
    redacted = ErrorRules.redact(text, api_key=api_key)
    return _PRODUCT_PATH.sub("/2/ai/[REDACTED]", redacted)


def validate_product_id(value: object) -> str:
    if isinstance(value, bool):
        raise LLMConfigError(message=_INVALID_PRODUCT_ID)
    if isinstance(value, int):
        canonical_int = int.__index__(value)
        if canonical_int > 0:
            return format(Decimal(canonical_int), "f")
    elif isinstance(value, str):
        plain = str.__str__(value)
        if plain.isascii() and plain.isdigit():
            canonical = plain.lstrip("0")
            if canonical:
                return canonical
    raise LLMConfigError(message=_INVALID_PRODUCT_ID)


def build_api_root(product_id: object) -> str:
    canonical_id = validate_product_id(product_id)
    return f"https://api.infomaniak.com/2/ai/{canonical_id}/openai/v1"
