"""Gemini thinking configuration assembly."""

from __future__ import annotations

from typing import Any


def build_thinking_config(
    provider_value: str | int | None,
    *,
    capture_reasoning: bool,
) -> dict[str, Any] | None:
    """Build Gemini's thinking settings from a resolved registry value."""
    thinking_config: dict[str, Any] = {}
    if isinstance(provider_value, int):
        thinking_config["thinkingBudget"] = provider_value
    elif isinstance(provider_value, str):
        thinking_config["thinkingLevel"] = provider_value

    if thinking_config:
        thinking_config["includeThoughts"] = False
    if capture_reasoning:
        thinking_config["includeThoughts"] = True
    return thinking_config or None


__all__ = ["build_thinking_config"]
