"""Gemini structured-output schema conversion."""

from __future__ import annotations

from typing import Any

from ..structured_output import validate_core_portable_schema


GOOGLE_SCHEMA_METADATA_TO_REMOVE = frozenset({"$schema", "$id"})


def build_structured_output_fields(adapter: Any, schema: dict) -> dict[str, Any]:
    """Build Gemini generation fields from a Core JSON Schema."""
    return {
        "responseMimeType": "application/json",
        "responseJsonSchema": adapter._to_google_schema(schema),
    }


def to_google_schema(self: Any, schema: dict) -> dict:
    """Convert a validated Core schema to Google's JSON Schema wire form."""
    validated_schema = validate_core_portable_schema(schema, provider="google")
    return self._convert_core_schema_to_google(validated_schema)


def convert_core_schema_to_google(self: Any, schema: dict) -> dict:
    schema = {
        key: value
        for key, value in schema.items()
        if key not in self._GOOGLE_SCHEMA_METADATA_TO_REMOVE
    }
    if "properties" in schema:
        schema["properties"] = {
            key: self._convert_core_schema_to_google(value)
            if isinstance(value, dict)
            else value
            for key, value in schema["properties"].items()
        }
    if "items" in schema and isinstance(schema["items"], dict):
        schema["items"] = self._convert_core_schema_to_google(schema["items"])
    return schema


__all__ = [
    "build_structured_output_fields",
    "to_google_schema",
    "convert_core_schema_to_google",
]
