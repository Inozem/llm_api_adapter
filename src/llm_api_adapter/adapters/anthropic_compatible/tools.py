"""Tool wire-format assembly for the Anthropic Messages protocol."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from ...models.tools.tool_spec import ToolSpec


def build_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]] | None:
    """Convert validated tools to Messages definitions without sharing schemas."""
    if not tools:
        return None
    return [
        {
            "name": tool.name,
            **({"description": tool.description} if tool.description else {}),
            "input_schema": deepcopy(tool.json_schema),
        }
        for tool in tools
    ]


def build_tool_choice(value: str | None) -> dict[str, str] | None:
    """Convert a normalized choice to the Messages wire representation."""
    if value is None:
        return None
    if value in {"auto", "none", "any"}:
        return {"type": value}
    return {"type": "tool", "name": value}


def build_tool_fields(
    tools: list[ToolSpec] | None,
    tool_choice: str | None,
    parallel_tool_calls: bool | None,
) -> dict[str, Any]:
    """Assemble present Messages tool request fields in their wire order."""
    fields: dict[str, Any] = {}
    definitions = build_tools(tools)
    if definitions is not None:
        fields["tools"] = definitions
    choice = build_tool_choice(tool_choice)
    if choice is not None:
        fields["tool_choice"] = choice
    if parallel_tool_calls is not None:
        fields["disable_parallel_tool_use"] = not parallel_tool_calls
    return fields


__all__ = ["build_tool_choice", "build_tool_fields", "build_tools"]
