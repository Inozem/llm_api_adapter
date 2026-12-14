"""Generic reasoning policy for OpenAI-compatible connections."""

from __future__ import annotations

from collections.abc import Callable

from ....llm_registry.reasoning import ReasoningResolution


def resolve_reasoning_effort(
    reasoning_level: str | int | None,
    *,
    resolve_reasoning_level: Callable[[str | int], ReasoningResolution],
) -> str | None:
    """Resolve only verified categorical effort, preserving generic warnings."""
    if reasoning_level is None:
        return None

    provider_value = resolve_reasoning_level(reasoning_level).provider_value
    if provider_value is None:
        return None
    if not isinstance(provider_value, str):
        raise TypeError("OpenAI reasoning resolution must produce a categorical value")
    return provider_value
