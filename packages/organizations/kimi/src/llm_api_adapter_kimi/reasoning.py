"""Kimi-specific reasoning request fields."""

from __future__ import annotations

from typing import Any

from llm_api_adapter.llm_registry.llm_registry import (
    CategoricalReasoningCapability,
    ModelSpec,
)


def apply_reasoning_options(
    payload: dict[str, Any],
    provider_value: str | int | None,
    model_spec: ModelSpec | None,
) -> None:
    """Apply Kimi's registered thinking or effort value to a request payload."""
    if provider_value is None:
        return
    if not isinstance(provider_value, str):
        raise TypeError("Kimi reasoning resolution must produce a string")
    capability = model_spec.reasoning_capability if model_spec is not None else None
    if not isinstance(capability, CategoricalReasoningCapability):
        return
    if provider_value == "none":
        payload["thinking"] = {"type": "disabled"}
    elif "enabled" not in capability.allowed_values:
        payload["reasoning_effort"] = provider_value
