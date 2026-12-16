"""Native Claude tool-choice policy."""

from __future__ import annotations

from typing import Optional

from ...errors.llm_api_error import ToolChoiceError


def validate_tool_choice(self, tool_choice: Optional[str]) -> None:
    """Validate tool choices against the selected Claude model profile."""
    if tool_choice is None:
        return
    allowed_modes = (
        self.model_spec.request_rules.allowed_tool_choice_modes
        if self.model_spec is not None
        else None
    )
    choice_mode = (
        tool_choice if tool_choice in {"auto", "none", "any"} else "tool"
    )
    if allowed_modes is not None and choice_mode not in allowed_modes:
        raise ToolChoiceError(
            detail=(
                f"Model {self.model!r} does not support forced tool use; "
                "use tool_choice='auto' or 'none'."
            )
        )


__all__ = ["validate_tool_choice"]
