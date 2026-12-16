"""Structured-output wire-format assembly for the Messages protocol."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..structured_output import validate_core_portable_schema


def build_structured_output_fields(schema: dict[str, Any]) -> dict[str, Any]:
    """Build Messages output configuration from a portable JSON Schema."""
    return {
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": validate_core_portable_schema(
                    deepcopy(schema), provider="anthropic"
                ),
            }
        }
    }


__all__ = ["build_structured_output_fields"]
