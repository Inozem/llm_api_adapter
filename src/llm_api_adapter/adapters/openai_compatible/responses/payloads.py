"""Pure Responses request and response mapping helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Dict, List, Optional

from ....errors.llm_api_error import LLMAPIClientError
from ....models.responses.chat_response import ChatResponse
from ....models.tools import ToolSpec
from ..common.usage import _apply_cache_usage
from .structured_output import build_structured_output_fields
from .tools import build_tool_choice, build_tools


def _malformed_responses_response() -> LLMAPIClientError:
    return LLMAPIClientError(
        message="The compatible server returned a malformed Responses response."
    )


def validate_responses_response(
    response: object,
    *,
    validate_raw_tool_arguments: Callable[[object], None],
    expected_status: str | None = None,
) -> None:
    """Validate a Responses envelope before normalization or stream mutation."""
    if not isinstance(response, Mapping):
        raise _malformed_responses_response()
    if "object" in response and response["object"] != "response":
        raise _malformed_responses_response()
    status = response.get("status")
    if status not in ("completed", "incomplete"):
        raise _malformed_responses_response()
    if expected_status is not None and status != expected_status:
        raise _malformed_responses_response()
    output = response.get("output")
    if not isinstance(output, list):
        raise _malformed_responses_response()

    for item in output:
        _validate_responses_output_item(item, validate_raw_tool_arguments)

    if response.get("incomplete_details") is not None:
        details = response["incomplete_details"]
        if not isinstance(details, Mapping):
            raise _malformed_responses_response()
        if "reason" in details and not isinstance(details["reason"], str):
            raise _malformed_responses_response()


def _validate_responses_output_item(
    item: object,
    validate_raw_tool_arguments: Callable[[object], None],
) -> None:
    """Validate one Responses output item and its message content."""
    if not isinstance(item, Mapping):
        raise _malformed_responses_response()
    item_type = item.get("type")
    if not isinstance(item_type, str) or not item_type:
        raise _malformed_responses_response()
    if "status" in item and (
        not isinstance(item["status"], str) or not item["status"]
    ):
        raise _malformed_responses_response()
    if item_type != "message":
        if item_type in ("function_call", "tool_call"):
            validate_raw_tool_arguments(item)
        return
    content = item.get("content")
    if not isinstance(content, list):
        raise _malformed_responses_response()
    for content_item in content:
        _validate_responses_content_item(content_item)


def _validate_responses_content_item(content_item: object) -> None:
    """Validate one Responses message content part."""
    if not isinstance(content_item, Mapping):
        raise _malformed_responses_response()
    content_type = content_item.get("type")
    if not isinstance(content_type, str) or not content_type:
        raise _malformed_responses_response()
    if content_type in ("output_text", "text"):
        if not isinstance(content_item.get("text"), str):
            raise _malformed_responses_response()
    elif content_type == "refusal":
        if not isinstance(content_item.get("refusal"), str):
            raise _malformed_responses_response()


class _ResponsesPayloadMixin:
    """Map already-selected common data to the Responses wire format."""

    def _build_responses_wire_params(
        self,
        *,
        input_items: List[Dict[str, Any]],
        instructions: Optional[str],
        tools: Optional[List[ToolSpec]],
        normalized_tool_choice: Optional[str],
        effective_schema: Optional[dict],
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "input": input_items,
            "tools": self._map_tools_to_openai_responses(tools),
            "tool_choice": self._map_tool_choice_to_openai_responses(
                normalized_tool_choice
            ),
        }
        if instructions is not None:
            params["instructions"] = instructions
        if effective_schema is not None:
            schema = self._to_openai_structured_output_schema(effective_schema)
            params.update(build_structured_output_fields(schema))
        return params

    def _normalize_responses_response(
        self,
        response: dict,
        *,
        capture_reasoning: bool,
    ) -> ChatResponse:
        parser_kwargs = {"capture_reasoning": True} if capture_reasoning else {}
        chat_response = ChatResponse.from_openai_responses_response(
            response,
            **parser_kwargs,
        )
        return _apply_cache_usage(
            chat_response,
            response,
            details_field="input_tokens_details",
        )

    def _map_tools_to_openai_responses(
        self,
        tools: Optional[List[ToolSpec]],
    ) -> Optional[List[Dict[str, Any]]]:
        return build_tools(tools)

    def _map_tool_choice_to_openai_responses(self, tool_choice: Any) -> Any:
        return build_tool_choice(tool_choice)
