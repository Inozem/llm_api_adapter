"""Chat Completions tool wire-format builders."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ....models.tools import ToolSpec


def build_tools(tools: Optional[List[ToolSpec]]) -> Optional[List[Dict[str, Any]]]:
    """Map tools to the nested Chat Completions wire format."""
    if not tools:
        return None
    mapped: List[Dict[str, Any]] = []
    for tool in tools:
        function_payload: Dict[str, Any] = {
            "name": tool.name,
            "parameters": tool.json_schema,
        }
        if tool.description:
            function_payload["description"] = tool.description
        mapped.append({"type": "function", "function": function_payload})
    return mapped


def build_tool_choice(tool_choice: Optional[str]) -> Any:
    """Map a normalized choice to the Chat Completions wire format."""
    if tool_choice is None:
        return None
    if tool_choice in ("auto", "none"):
        return tool_choice
    if tool_choice == "any":
        return "required"
    return {"type": "function", "function": {"name": tool_choice}}
