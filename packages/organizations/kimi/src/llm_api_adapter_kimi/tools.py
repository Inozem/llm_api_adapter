"""Kimi-specific tool-choice restrictions."""

from __future__ import annotations

from llm_api_adapter.errors.llm_api_error import ToolChoiceError
from llm_api_adapter.llm_registry.llm_registry import ModelSpec


def validate_parallel_tool_calls(parallel_tool_calls: bool | None) -> None:
    """Reject the unsupported Kimi parallel tool control before request building."""
    if parallel_tool_calls is not None:
        raise NotImplementedError(
            "Kimi parallel_tool_calls control is not implemented because "
            "the Chat Completions API has no documented parameter for it",
        )


def validate_tool_choice(
    tool_choice: str | None,
    *,
    model: str,
    model_spec: ModelSpec | None,
) -> None:
    """Reject normalized choice modes that the registered Kimi model forbids."""
    if tool_choice is None:
        return
    allowed_modes = (
        model_spec.request_rules.allowed_tool_choice_modes
        if model_spec is not None
        else None
    )
    if allowed_modes is None:
        return
    mode = tool_choice if tool_choice in {"auto", "none", "any"} else "tool"
    if mode not in allowed_modes:
        allowed = ", ".join(sorted(allowed_modes))
        raise ToolChoiceError(
            detail=(
                f"Model {model!r} does not support tool_choice mode "
                f"{mode!r}; allowed modes: {allowed}."
            ),
        )
