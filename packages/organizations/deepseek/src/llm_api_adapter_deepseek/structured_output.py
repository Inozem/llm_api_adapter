"""DeepSeek's native structured-output request fields."""

from __future__ import annotations

from typing import Any


def build_structured_output_fields(
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Build the Responses JSON Schema fields without unsupported strict mode."""
    return {
        "text": {
            "format": {
                "type": "json_schema",
                "name": "response",
                "schema": schema,
            },
        },
    }
