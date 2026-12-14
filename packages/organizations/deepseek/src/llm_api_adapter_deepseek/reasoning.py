"""DeepSeek Responses reasoning policy and opaque continuation replay."""

from __future__ import annotations

from copy import deepcopy
import logging
from typing import Any, Callable, Mapping, Optional
import warnings

from llm_api_adapter.errors.config_errors import LLMConfigError
from llm_api_adapter.llm_registry.reasoning import ReasoningResolution
from llm_api_adapter.models.messages.chat_message import Messages, ToolMessage
from llm_api_adapter.models.responses.chat_response import ChatResponse

from .errors import provider_value_contains_pdf_echo


REASONING_REPLAY_KEY = "deepseek.reasoning_replay"


def reasoning_level_for_function_tool_request(
    normalized_tool_choice: Optional[str],
    messages: Messages,
    reasoning_level: Optional[str | int],
    *,
    resolve_reasoning_level: Callable[[str | int], ReasoningResolution],
    warning_logger: logging.Logger,
) -> Optional[str | int]:
    """Disable thinking during named function calls and tool-result continuations."""
    named_tool_choice = normalized_tool_choice not in {None, "auto", "none", "any"}
    has_tool_result = any(isinstance(message, ToolMessage) for message in messages.items)
    if not named_tool_choice and not has_tool_result:
        return reasoning_level

    resolved_level = (
        resolve_reasoning_level(reasoning_level).provider_value
        if reasoning_level is not None
        else None
    )
    if resolved_level != "none":
        message = (
            "DeepSeek disables reasoning (reasoning_level='none') for a "
            "named tool_choice or tool-result continuation because its "
            "thinking mode rejects that function-tool combination."
        )
        warnings.warn(message, UserWarning, stacklevel=3)
        warning_logger.warning(message)
    return "none"


def apply_reasoning_options(
    parameters: dict[str, Any],
    reasoning_level: Optional[str | int],
    *,
    resolve_reasoning_level: Callable[[str | int], ReasoningResolution],
) -> None:
    """Add DeepSeek's reasoning effort field when resolution yields a string."""
    if reasoning_level is None:
        return
    provider_value = resolve_reasoning_level(reasoning_level).provider_value
    if isinstance(provider_value, str):
        parameters["reasoning"] = {"effort": provider_value}


def replay_from_previous_response(
    previous_response: Optional[ChatResponse],
    model: str,
) -> tuple[dict[str, Any], ...]:
    """Return validated opaque reasoning items from one matching DeepSeek reply."""
    if previous_response is None:
        return ()
    provider_data = previous_response.provider_data
    if not isinstance(provider_data, Mapping):
        return ()
    replay = provider_data.get(REASONING_REPLAY_KEY)
    if replay is None:
        return ()
    if not isinstance(replay, Mapping):
        raise LLMConfigError(
            detail="DeepSeek previous_response contains invalid reasoning replay data",
        )
    if previous_response.model != model:
        raise LLMConfigError(detail="DeepSeek previous_response model does not match this request")
    if replay.get("model") != model:
        raise LLMConfigError(detail="DeepSeek reasoning replay model does not match this request")
    if replay.get("response_id") != previous_response.response_id:
        raise LLMConfigError(detail="DeepSeek reasoning replay does not match previous_response")
    return validate_reasoning_replay_items(replay.get("items"))


def validate_reasoning_replay_items(value: Any) -> tuple[dict[str, Any], ...]:
    """Permit only normalized Responses reasoning input items to be replayed."""
    if not isinstance(value, list) or not value:
        raise LLMConfigError(detail="DeepSeek reasoning replay must contain reasoning items")
    replay_items: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping) or item.get("type") != "reasoning":
            raise LLMConfigError(detail="DeepSeek reasoning replay contains an invalid item")
        raw_content = item.get("content")
        if not isinstance(raw_content, list) or not raw_content:
            raise LLMConfigError(detail="DeepSeek reasoning replay item has invalid content")
        content: list[dict[str, str]] = []
        for part in raw_content:
            if (
                not isinstance(part, Mapping)
                or part.get("type") != "reasoning_text"
                or not isinstance(part.get("text"), str)
                or not part["text"]
            ):
                raise LLMConfigError(
                    detail="DeepSeek reasoning replay contains invalid reasoning text",
                )
            content.append({"type": "reasoning_text", "text": part["text"]})
        replay_items.append({"type": "reasoning", "content": content})
    return tuple(replay_items)


def store_reasoning_replay(
    chat_response: ChatResponse,
    response: Mapping[str, Any],
    *,
    model: str,
    upload_ids: tuple[str, ...] = (),
    pdf_contents: tuple[bytes, ...] = (),
) -> None:
    """Keep sanitized continuation material opaque and outside visible fields."""
    items = reasoning_replay_items(response.get("output"))
    if upload_ids or pdf_contents:
        items = scrub_reasoning_replay_items(
            items,
            upload_ids=upload_ids,
            pdf_contents=pdf_contents,
        )
    if not items:
        return
    chat_response.provider_data = {
        REASONING_REPLAY_KEY: {
            "model": chat_response.model or model,
            "response_id": chat_response.response_id,
            "items": items,
        },
    }


def reasoning_replay_items(raw_output: Any) -> list[dict[str, Any]]:
    """Extract only replayable reasoning text from Responses output."""
    if not isinstance(raw_output, list):
        return []
    replay_items: list[dict[str, Any]] = []
    for item in raw_output:
        if not isinstance(item, Mapping) or item.get("type") != "reasoning":
            continue
        content: list[dict[str, str]] = []
        raw_content = item.get("content")
        if isinstance(raw_content, list):
            for part in raw_content:
                if (
                    isinstance(part, Mapping)
                    and part.get("type") == "reasoning_text"
                    and isinstance(part.get("text"), str)
                    and part["text"]
                ):
                    content.append({"type": "reasoning_text", "text": part["text"]})
        legacy_content = item.get("reasoning_content")
        if isinstance(legacy_content, str) and legacy_content:
            content.append({"type": "reasoning_text", "text": legacy_content})
        if content:
            replay_items.append({"type": "reasoning", "content": content})
    return replay_items


def scrub_reasoning_replay_items(
    items: list[dict[str, Any]],
    *,
    upload_ids: tuple[str, ...],
    pdf_contents: tuple[bytes, ...],
) -> list[dict[str, Any]]:
    """Redact request-local PDF echoes while retaining unrelated replay text."""
    scrubbed_items: list[dict[str, Any]] = []
    for item in items:
        cleaned = {**item}
        content = []
        for part in item.get("content", []):
            text = part.get("text", "")
            for upload_id in upload_ids:
                text = text.replace(upload_id, "[redacted]")
            if provider_value_contains_pdf_echo(text, pdf_contents):
                text = "[DeepSeek PDF content redacted]"
            content.append({**part, "text": text})
        cleaned["content"] = content
        scrubbed_items.append(cleaned)
    return scrubbed_items


def insert_reasoning_replay(
    input_items: list[dict[str, Any]],
    assistant_start: Optional[int],
    reasoning_replay: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    """Insert copied replay immediately before the matching assistant history."""
    if not reasoning_replay:
        return input_items
    if assistant_start is None:
        raise LLMConfigError(
            detail=(
                "DeepSeek reasoning replay requires the matching prior assistant message "
                "in the supplied history"
            ),
        )
    input_items[assistant_start:assistant_start] = deepcopy(list(reasoning_replay))
    return input_items
