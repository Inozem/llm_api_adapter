"""Reasoning policy for unverified Anthropic Messages connections."""

from __future__ import annotations

import warnings
from ...errors.config_errors import LLMReasoningLevelError
from ...llm_registry.reasoning import CANONICAL_REASONING_LEVELS


def validate_generic_reasoning(reasoning_level: str | int | None) -> None:
    """Validate common reasoning controls and warn when a generic model ignores them."""
    if reasoning_level is None:
        return
    if isinstance(reasoning_level, bool) or not isinstance(reasoning_level, (str, int)):
        raise LLMReasoningLevelError(
            message="Invalid reasoning level.",
            detail="reasoning_level must be a canonical string or non-negative integer.",
        )
    if isinstance(reasoning_level, int) and reasoning_level < 0:
        raise LLMReasoningLevelError(
            message="Invalid reasoning level.",
            detail="reasoning_level must be a non-negative integer.",
        )
    if isinstance(reasoning_level, str) and reasoning_level not in {
        *CANONICAL_REASONING_LEVELS
    }:
        raise LLMReasoningLevelError(message="Invalid reasoning level.")
    warnings.warn(
        "Reasoning controls are ignored for unverified compatible models.",
        UserWarning,
        stacklevel=3,
    )


__all__ = ["validate_generic_reasoning"]
