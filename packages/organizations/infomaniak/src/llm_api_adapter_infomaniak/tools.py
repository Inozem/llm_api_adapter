"""Infomaniak-specific normalized tool-choice validation."""

from __future__ import annotations

from llm_api_adapter.errors.llm_api_error import ToolChoiceError
from llm_api_adapter.llm_registry.llm_registry import ModelSpec

from .registry import ORGANIZATION_DATA


def resolve_serial_tool_calls(model: str) -> bool | None:
    """Return the exact registered model's serial tool-call policy, if declared."""
    profile = ORGANIZATION_DATA.get("models", {}).get(model)
    if profile is None:
        return None
    return profile.get("serial_tool_calls")


def validate_tool_choice(
    tool_choice: str | None,
    *,
    tools_present: bool,
    model: str,
    model_spec: ModelSpec | None,
) -> None:
    """Validate the effective choice mode against the registered model rules."""
    allowed_modes = (
        model_spec.request_rules.allowed_tool_choice_modes
        if model_spec is not None
        else None
    )
    if allowed_modes is None or not (tools_present or tool_choice is not None):
        return
    choice = tool_choice or "auto"
    mode = choice if choice in {"auto", "none", "any"} else "tool"
    if mode not in allowed_modes:
        raise ToolChoiceError(
            detail=(
                f"Model {model!r} does not support tool_choice mode "
                f"{mode!r}; allowed modes: {', '.join(sorted(allowed_modes))}."
            ),
        )
