"""Native Claude thinking and token-budget policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...errors.config_errors import LLMReasoningLevelError

if TYPE_CHECKING:
    from .adapter import AnthropicAdapter


def validate_reasoning_and_tokens(
    self,
    max_tokens: int,
    reasoning_level: int | str,
    normalized_reasoning_level: int,
) -> None:
    """Validate that output token capacity exceeds the thinking budget."""
    if max_tokens <= normalized_reasoning_level:
        raise LLMReasoningLevelError(
            detail=(
                f"Provided max_tokens={max_tokens}, "
                f"reasoning_level={normalized_reasoning_level} "
                f"(requested '{reasoning_level}'). "
                f"Increase max_tokens above {normalized_reasoning_level} "
                "or reduce reasoning_level."
            )
        )


def apply_reasoning_options(
    self: AnthropicAdapter,
    params: dict,
    max_tokens: int,
    reasoning_level: int | str,
    provider_value: int | str,
) -> None:
    """Map a resolved Claude thinking level to native request fields."""
    if isinstance(provider_value, int):
        self.validate_reasoning_and_tokens(
            max_tokens=max_tokens,
            reasoning_level=reasoning_level,
            normalized_reasoning_level=provider_value,
        )
        params["budget_tokens"] = provider_value
    elif isinstance(provider_value, str):
        params["effort"] = provider_value


__all__ = ["apply_reasoning_options", "validate_reasoning_and_tokens"]
