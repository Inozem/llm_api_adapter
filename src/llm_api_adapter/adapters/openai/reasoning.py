"""Native OpenAI reasoning effort policy."""

from __future__ import annotations

from collections.abc import Callable

from ..openai_compatible.common.reasoning import (
    resolve_reasoning_effort as _resolve_common_reasoning_effort,
)
from ...llm_registry.reasoning import ReasoningResolution


def resolve_reasoning_effort(
    reasoning_level: str | int | None,
    *,
    resolve_reasoning_level: Callable[[str | int], ReasoningResolution],
    is_reasoning: bool,
) -> str | None:
    """Resolve OpenAI effort while preserving its reasoning-model default."""
    if reasoning_level is None:
        return "none" if is_reasoning else None

    return _resolve_common_reasoning_effort(
        reasoning_level,
        resolve_reasoning_level=resolve_reasoning_level,
    )
