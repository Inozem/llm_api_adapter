"""Gemini tool declaration and choice conversion."""

from __future__ import annotations

from typing import Any

from ...models.tools import ToolSpec


def build_tools(adapter: Any, tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Convert validated tool definitions to Gemini function declarations."""
    return [adapter._to_google_function_declaration(tool) for tool in tools]


def build_tool_declaration(self: Any, tool: ToolSpec) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "name": tool.name,
        "parametersJsonSchema": tool.json_schema,
    }
    if tool.description:
        declaration["description"] = tool.description
    return declaration


def build_tool_choice(
    self: Any,
    tool_choice: str | None,
) -> dict[str, Any] | None:
    """Convert a normalized choice to Gemini's function calling config."""
    if tool_choice is None:
        return None
    if tool_choice == "none":
        mode = "NONE"
        allowed_function_names = None
    elif tool_choice == "auto":
        mode = "AUTO"
        allowed_function_names = None
    elif tool_choice == "any":
        mode = "ANY"
        allowed_function_names = None
    else:
        mode = "ANY"
        allowed_function_names = [tool_choice]
    function_calling_config: dict[str, Any] = {"mode": mode}
    if allowed_function_names:
        function_calling_config["allowedFunctionNames"] = allowed_function_names
    return {"functionCallingConfig": function_calling_config}


__all__ = ["build_tools", "build_tool_declaration", "build_tool_choice"]
