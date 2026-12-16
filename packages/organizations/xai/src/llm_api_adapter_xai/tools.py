"""xAI-specific validation for Responses API tools."""

from __future__ import annotations

from typing import Any, Optional

from llm_api_adapter.adapters.openai_compatible.responses.payloads import (
    _ResponsesPayloadMixin,
)
from llm_api_adapter.errors.llm_api_error import InvalidToolSchemaError
from llm_api_adapter.models.tools import ToolSpec


def build_tools(tools: Optional[list[ToolSpec]]) -> Optional[list[dict[str, Any]]]:
    """Validate xAI descriptions, then use the shared Responses wire builder."""
    if not tools:
        return None
    for tool in tools:
        if not isinstance(tool.description, str) or not tool.description.strip():
            raise InvalidToolSchemaError(
                detail=f"xAI function {tool.name!r} requires a description",
            )
    return _ResponsesPayloadMixin()._map_tools_to_openai_responses(tools)
