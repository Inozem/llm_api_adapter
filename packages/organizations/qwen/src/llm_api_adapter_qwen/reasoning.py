"""Qwen-specific thinking and forced-tool request policy."""

from __future__ import annotations

from collections.abc import Mapping
import logging
from typing import Any
import warnings

from .registry import _qwen_model_policy
from .request_rules import forced_tool_reasoning_modes


_adapter_logger = logging.getLogger("llm_api_adapter_qwen.adapter")


def apply_reasoning_options(
    payload: dict[str, Any],
    provider_value: str | int | None,
) -> None:
    """Serialize registry-resolved Qwen thinking controls."""
    if provider_value is None:
        return

    if isinstance(provider_value, int):
        payload["thinking"] = (
            {"type": "disabled"}
            if provider_value == 0
            else {"type": "enabled", "budget_tokens": provider_value}
        )
        return
    if isinstance(provider_value, str):
        if provider_value == "none":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload.setdefault("output_config", {})["effort"] = provider_value


def disable_thinking_for_forced_tool_choice(
    payload: dict[str, Any],
    *,
    normalized_tool_choice: str | None,
) -> None:
    """Apply Model Studio's forced-tool restriction before transport."""
    if normalized_tool_choice in {None, "auto", "none"}:
        return

    thinking = payload.get("thinking")
    if isinstance(thinking, Mapping) and thinking.get("type") == "disabled":
        return

    output_config = payload.get("output_config")
    if isinstance(output_config, dict):
        output_config.pop("effort", None)
        if not output_config:
            payload.pop("output_config")
    payload["thinking"] = {"type": "disabled"}

    message = (
        "Qwen disabled thinking because forced tool_choice ('any' or a named "
        "tool) is unsupported in thinking mode. Pass reasoning_level='none' "
        "to make this choice explicit."
    )
    warnings.warn(message, UserWarning, stacklevel=4)
    _adapter_logger.warning(message)


def forced_tool_reasoning_mode(
    model: str,
    normalized_tool_choice: str | None,
) -> str | None:
    """Return the declared any/tool rule matching this normalized choice."""
    declared_modes = forced_tool_reasoning_modes(model)
    normalized_mode = (
        "any"
        if normalized_tool_choice == "any"
        else "tool"
        if normalized_tool_choice not in {None, "auto", "none"}
        else normalized_tool_choice
    )
    if declared_modes and normalized_mode in declared_modes:
        return normalized_mode
    return None


def validate_reasoning_output_limit(
    model: str,
    payload: Mapping[str, Any],
    max_tokens: int,
) -> None:
    """Check max_tokens against the effective Qwen reasoning mode."""
    policy = _qwen_model_policy(model)
    modes = policy.reasoning_modes if policy is not None else None
    if modes is None:
        return
    thinking = payload.get("thinking")
    mode = (
        "disabled"
        if isinstance(thinking, Mapping) and thinking.get("type") == "disabled"
        else "enabled"
        if (
            isinstance(thinking, Mapping) and thinking.get("type") == "enabled"
        )
        or (
            isinstance(payload.get("output_config"), Mapping)
            and "effort" in payload["output_config"]
        )
        else modes.default
    )
    if max_tokens > getattr(modes, mode).max_output_tokens:
        raise ValueError("max_tokens exceeds the Qwen reasoning mode output limit")


__all__ = [
    "apply_reasoning_options",
    "disable_thinking_for_forced_tool_choice",
    "forced_tool_reasoning_mode",
    "validate_reasoning_output_limit",
]
