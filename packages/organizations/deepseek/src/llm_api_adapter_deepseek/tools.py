"""DeepSeek-specific tool description validation."""

from __future__ import annotations

from typing import Optional

from llm_api_adapter.errors.llm_api_error import InvalidToolSchemaError
from llm_api_adapter.models.tools import ToolSpec


def validate_tool_descriptions(tools: Optional[list[ToolSpec]]) -> None:
    """Require descriptions for DeepSeek function tools."""
    if tools:
        for tool in tools:
            if not isinstance(tool.description, str) or not tool.description.strip():
                raise InvalidToolSchemaError(
                    detail=f"DeepSeek function {tool.name!r} requires a description",
                )
