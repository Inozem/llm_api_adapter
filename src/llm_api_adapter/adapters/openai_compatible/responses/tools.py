"""Responses tool wire-format builders."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ....models.tools import ToolSpec


def build_tools(tools: Optional[List[ToolSpec]]) -> Optional[List[Dict[str, Any]]]:
    """Map tools to the flat Responses wire format."""
    if not tools:
        return None
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.json_schema,
        }
        for tool in tools
    ]


def build_tool_choice(tool_choice: Any) -> Any:
    """Map a normalized choice to the Responses wire format."""
    if tool_choice is None:
        return None
    if tool_choice == "auto":
        return "auto"
    if tool_choice == "none":
        return "none"
    if tool_choice == "any":
        return "required"
    if isinstance(tool_choice, str):
        return {"type": "function", "name": tool_choice}
    return tool_choice
