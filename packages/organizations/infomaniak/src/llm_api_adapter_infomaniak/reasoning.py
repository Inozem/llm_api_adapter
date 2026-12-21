"""Infomaniak native reasoning payload extraction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def completed_reasoning(response: Any) -> str | None:
    """Read nonblank reasoning from the first completed chat choice."""
    choices = response.get("choices")
    message = (
        choices[0].get("message")
        if isinstance(choices, list)
        and choices
        and isinstance(choices[0], Mapping)
        else None
    )
    reasoning = message.get("reasoning") if isinstance(message, Mapping) else None
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    return None


def stream_reasoning_fragments(payload: Any) -> tuple[str, ...]:
    """Read nonempty reasoning from stream deltas belonging to choice zero."""
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    if not isinstance(choices, list):
        return ()
    fragments = []
    for choice in choices:
        if not isinstance(choice, Mapping) or choice.get("index", 0) != 0:
            continue
        delta = choice.get("delta")
        text = delta.get("reasoning") if isinstance(delta, Mapping) else None
        if isinstance(text, str) and text:
            fragments.append(text)
    return tuple(fragments)
