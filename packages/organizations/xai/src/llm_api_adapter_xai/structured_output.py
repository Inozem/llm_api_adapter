"""xAI's restrictions on top of the Core portable schema profile."""

from __future__ import annotations

import re
from typing import Any

from llm_api_adapter.errors.llm_api_error import JSONSchemaError


def validate_xai_schema(schema: dict) -> dict:
    """Reject schema forms that xAI documents as a 400 response."""
    _validate_schema_node(schema, path="$")
    return schema


def _validate_schema_node(node: Any, *, path: str) -> None:
    if isinstance(node, bool):
        raise JSONSchemaError(
            detail=(
                f"xAI structured output rejects boolean schemas at {path}; "
                "use an object schema instead."
            ),
        )
    if not isinstance(node, dict):
        return
    if "minContains" in node or "maxContains" in node:
        raise JSONSchemaError(
            detail=f"xAI structured output rejects minContains/maxContains at {path}.",
        )
    if isinstance(node.get("items"), list):
        raise JSONSchemaError(
            detail=(
                f"xAI structured output rejects an items array at {path}; "
                "use prefixItems for tuple validation."
            ),
        )
    for keyword in ("enum", "anyOf"):
        value = node.get(keyword)
        if isinstance(value, list) and not value:
            raise JSONSchemaError(
                detail=f"xAI structured output rejects an empty {keyword} at {path}.",
            )
    pattern = node.get("pattern")
    if isinstance(pattern, str) and re.search(r"(?<!\\)\\(?:[1-9]|[bBpP]|k<)", pattern):
        raise JSONSchemaError(
            detail=(
                "xAI structured output does not support this regex construct "
                f"at {path}.pattern."
            ),
        )
    for keyword in ("properties", "$defs", "dependentSchemas"):
        _validate_schema_mapping(node.get(keyword), path=f"{path}.{keyword}")
    for keyword in (
        "items",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
    ):
        value = node.get(keyword)
        if value is not None:
            _validate_schema_node(value, path=f"{path}.{keyword}")
    additional_properties = node.get("additionalProperties")
    if isinstance(additional_properties, dict):
        _validate_schema_node(additional_properties, path=f"{path}.additionalProperties")
    for keyword in ("allOf", "anyOf", "oneOf", "prefixItems"):
        value = node.get(keyword)
        if isinstance(value, list):
            for index, item in enumerate(value):
                _validate_schema_node(item, path=f"{path}.{keyword}[{index}]")


def _validate_schema_mapping(value: Any, *, path: str) -> None:
    if isinstance(value, dict):
        for name, schema in value.items():
            _validate_schema_node(schema, path=f"{path}.{name}")
