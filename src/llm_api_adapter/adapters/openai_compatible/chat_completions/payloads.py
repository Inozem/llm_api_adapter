"""Shared Chat Completions request and response mapping."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from ....errors.llm_api_error import LLMAPIClientError
from ....models.messages.chat_message import Messages
from ....models.responses.chat_response import ChatResponse
from ....models.tools import ToolSpec
from ..common.usage import _apply_cache_usage
from .structured_output import build_structured_output_fields
from .tools import build_tool_choice, build_tools


class _ChatCompletionsPayloadMixin:
    """Build and normalize the shared Chat Completions wire contract."""

    def _normalize_chat_completions_response(
        self,
        response: dict,
    ) -> ChatResponse:
        """Normalize a complete Chat Completions response before finalization."""
        chat_response = ChatResponse.from_openai_response(response)
        return _apply_cache_usage(
            chat_response,
            response,
            details_field="prompt_tokens_details",
        )

    def _validate_chat_completions_stream_event(self, event: Any) -> None:
        """Hook for organization-specific validation of Chat Completions events."""

    def _build_chat_completions_params(
        self,
        *,
        normalized_messages: Messages,
        tools: Optional[List[ToolSpec]],
        normalized_tool_choice: Optional[str],
        parallel_tool_calls: Optional[bool],
        effective_schema: Optional[dict],
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "messages": normalized_messages.to_openai(),
            "tools": self._map_tools_to_openai(tools),
            "tool_choice": self._map_tool_choice_to_openai(
                normalized_tool_choice
            ),
            "parallel_tool_calls": parallel_tool_calls,
        }
        if effective_schema is not None:
            schema = self._to_openai_structured_output_schema(effective_schema)
            params.update(build_structured_output_fields(schema))
        return params

    def _map_tools_to_openai(
        self,
        tools: Optional[List[ToolSpec]],
    ) -> Optional[List[Dict[str, Any]]]:
        return build_tools(tools)

    def _map_tool_choice_to_openai(self, tool_choice: Optional[str]) -> Any:
        return build_tool_choice(tool_choice)

    @classmethod
    def _validate_chat_tool_arguments(cls, message: Mapping[str, object]) -> None:
        """Validate the consumed Chat call form; standard calls take precedence
        over the legacy function_call field in the shared factory.
        """
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            for call in tool_calls:
                if not isinstance(call, Mapping):
                    raise cls._invalid_compatible_tool_arguments()
                function = call.get("function")
                if not isinstance(function, Mapping):
                    raise cls._invalid_compatible_tool_arguments()
                cls._validate_raw_tool_arguments(function)
            return

        legacy_call = message.get("function_call")
        if isinstance(legacy_call, Mapping) and legacy_call:
            cls._validate_raw_tool_arguments(legacy_call)


def malformed_compatible_chat_completions_response() -> LLMAPIClientError:
    return LLMAPIClientError(
        message="The compatible server returned a malformed Chat Completions response."
    )


def validate_compatible_message_fields(message: Mapping[str, object]) -> None:
    """Validate message fields before the shared normalizer can coerce them."""
    for field in ("content", "refusal"):
        if (
            field in message
            and message[field] is not None
            and not isinstance(message[field], str)
        ):
            raise malformed_compatible_chat_completions_response()
    if (
        "tool_calls" in message
        and message["tool_calls"] is not None
        and not isinstance(message["tool_calls"], list)
    ):
        raise malformed_compatible_chat_completions_response()
    if (
        "function_call" in message
        and message["function_call"] is not None
        and not isinstance(message["function_call"], Mapping)
    ):
        raise malformed_compatible_chat_completions_response()


def validate_compatible_chat_completions_response(
    response: object,
) -> Mapping[str, object]:
    """Validate a complete compatible reply and return its assistant message."""
    if not isinstance(response, Mapping):
        raise malformed_compatible_chat_completions_response()
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise malformed_compatible_chat_completions_response()
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise malformed_compatible_chat_completions_response()
    message = choice.get("message")
    finish_reason = choice.get("finish_reason")
    if (
        not isinstance(message, Mapping)
        or not isinstance(finish_reason, str)
        or not finish_reason.strip()
    ):
        raise malformed_compatible_chat_completions_response()
    validate_compatible_message_fields(message)
    return message
