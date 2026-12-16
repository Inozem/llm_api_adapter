"""Z.ai-specific tool declaration and choice validation."""

from __future__ import annotations

from llm_api_adapter.errors.llm_api_error import ToolChoiceError
from llm_api_adapter.models.tools.tool_spec import ToolSpec


def validate_tool_count(tools: list[ToolSpec] | None) -> None:
    """Reject declarations beyond the Z.ai Chat Completions request limit."""
    if tools and len(tools) > 128:
        raise ValueError("Z.ai supports at most 128 function tools per request")


def validate_tool_choice(tool_choice: str | None, *, model: str) -> None:
    """Reject normalized choices outside the Z.ai native capability profile."""
    if tool_choice is None:
        return
    if tool_choice != "auto":
        raise ToolChoiceError(
            detail=(
                f"Z.ai model {model!r} supports only tool_choice='auto'; "
                f"received {tool_choice!r}"
            ),
        )
