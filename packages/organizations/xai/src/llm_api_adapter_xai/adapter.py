"""Adapter for xAI's official Responses API."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional

from llm_api_adapter.adapters.base_adapter import (
    LLMAdapterBase,
)
from llm_api_adapter.adapters.structured_output import (
    validate_core_portable_schema,
)
from llm_api_adapter.errors.llm_api_error import (
    InvalidToolSchemaError,
    JSONSchemaError,
    LLMAPIClientError,
)
from llm_api_adapter.models.messages.chat_message import (
    AIMessage,
    Messages,
    Prompt,
    UserMessage,
)
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
from llm_api_adapter.adapters.openai_compatible.responses.payloads import (
    _ResponsesPayloadMixin,
)

from . import documents as _documents
from .errors import XAI_ERROR_POLICY
from . import usage as _usage
from .clients import XAIResponsesAsyncClient, XAIResponsesSyncClient
from . import streaming as _streaming


def _resolve_xai_responses_input(
    messages: Messages,
    *,
    uploaded_document_ids: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Resolve the current adapter serializer at request materialization time."""
    return XAIAdapter._to_xai_responses_input(
        messages,
        uploaded_document_ids=uploaded_document_ids,
    )


@dataclass(repr=False)
class XAIAdapter(OpenAICompatibleAdapter):
    """Map the shared text-chat contract to xAI's Responses API."""

    company: str = "xai"
    endpoint: str = "https://api.x.ai/v1/responses"
    error_rules = XAI_ERROR_POLICY
    base_url: ClassVar[str] = ""
    api_variant: ClassVar[Optional[str]] = None
    _client: XAIResponsesSyncClient = field(init=False, repr=False, compare=False)
    _async_client: XAIResponsesAsyncClient = field(
        init=False,
        repr=False,
        compare=False,
    )

    astream_chat = _streaming.astream_chat
    _iter_provider_stream_events = _streaming._iter_provider_stream_events
    _consume_responses_stream_event = _streaming._consume_responses_stream_event
    _consume_responses_stream_event_async = (
        _streaming._consume_responses_stream_event_async
    )
    _defer_reasoning_usage_error = _streaming._defer_reasoning_usage_error
    _handle_responses_reasoning_delta = (
        _streaming._handle_responses_reasoning_delta
    )
    _handle_responses_reasoning_delta_async = (
        _streaming._handle_responses_reasoning_delta_async
    )
    _normalize_stream_usage = staticmethod(_streaming._normalize_stream_usage)
    _finalize_responses_stream = _streaming._finalize_responses_stream

    def __post_init__(self) -> None:
        LLMAdapterBase.__post_init__(self)
        self._client = XAIResponsesSyncClient._create_native_client(
            api_key=self.api_key,
            transport=self.transport,
            endpoint=self.endpoint,
        )
        self._async_client = XAIResponsesAsyncClient._create_native_client(
            api_key=self.api_key,
            endpoint=self.endpoint,
        )

    def _create_sync_client(self):
        return XAIResponsesSyncClient._create_sync_client(
            self._client, _resolve_xai_responses_input,
            error_rules=self.error_rules,
        )

    def _create_async_client(self):
        return XAIResponsesAsyncClient._create_async_client(
            self._async_client, _resolve_xai_responses_input,
            error_rules=self.error_rules,
        )

    def _resolve_protocol_reasoning_effort(
        self,
        reasoning_level: Optional[str | int],
    ) -> None:
        return None

    def _build_responses_chat_params(
        self,
        *,
        normalized_messages: Messages,
        tools: Optional[List[ToolSpec]],
        normalized_tool_choice: Optional[str],
        previous_response: Optional[ChatResponse],
        effective_schema: Optional[dict],
        capture_reasoning: bool,
    ) -> dict[str, Any]:
        del normalized_messages, previous_response, capture_reasoning
        params = self._build_responses_wire_params(
            input_items=[],
            instructions=None,
            tools=tools,
            normalized_tool_choice=normalized_tool_choice,
            effective_schema=effective_schema,
        )
        return params

    def _map_tools_to_openai_responses(
        self,
        tools: Optional[List[ToolSpec]],
    ) -> Optional[list[dict[str, Any]]]:
        return self._map_tools(tools)

    def _to_openai_structured_output_schema(self, schema: dict) -> dict:
        schema = self._validate_xai_structured_schema(schema)
        return validate_core_portable_schema(schema, provider="xai")

    def _build_chat_params(self, **kwargs: Any) -> dict[str, Any]:
        params = super()._build_chat_params(**kwargs)
        if "max_tokens" in params:
            params["max_output_tokens"] = params.pop("max_tokens")
        return self._postprocess_generation_params(params, kwargs)

    def _build_stream_params(self, **kwargs: Any) -> dict[str, Any]:
        params = super()._build_stream_params(**kwargs)
        return self._postprocess_generation_params(params, kwargs)

    def _postprocess_generation_params(
        self,
        params: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        params.pop("reasoning_effort", None)
        reasoning_level = kwargs.get("reasoning_level")
        if reasoning_level is not None:
            provider_value = self._resolve_reasoning_level(
                reasoning_level,
            ).provider_value
            if isinstance(provider_value, str):
                params["reasoning"] = {"effort": provider_value}
        parallel_tool_calls = kwargs.get("parallel_tool_calls")
        if parallel_tool_calls is not None:
            params["parallel_tool_calls"] = parallel_tool_calls
        params["normalized_messages"] = kwargs["normalized_messages"]
        return params

    def _normalize_responses_response(
        self,
        response: dict,
        *,
        capture_reasoning: bool,
    ) -> ChatResponse:
        chat_response = self._parse_response(
            response,
            capture_reasoning=capture_reasoning,
        )
        _usage._attach_reported_cost_receipt(chat_response, response)
        return chat_response

    def _finalize_chat_response(
        self,
        chat_response: ChatResponse,
        *,
        effective_schema: Optional[dict],
        response_model: Optional[Any],
    ) -> ChatResponse:
        try:
            return super()._finalize_chat_response(
                chat_response,
                effective_schema=effective_schema,
                response_model=response_model,
            )
        finally:
            _usage._pop_reported_cost_receipt(chat_response)

    def _apply_response_pricing(self, chat_response: ChatResponse) -> None:
        receipt = _usage._take_reported_cost_receipt(chat_response)
        LLMAdapterBase._apply_response_pricing(self, chat_response)
        if receipt is not None:
            _usage._apply_reported_cost(chat_response, receipt.ticks)

    def handle_error(self, error: Exception, error_message: str | None = None):
        LLMAdapterBase.handle_error(self, error, error_message)

    def _validate_responses_stream_event(self, event):
        if XAIResponsesSyncClient._is_failed_stream_event(event):
            error_handler = getattr(event, "error_handler", None)
            source_event = getattr(event, "source_event", event)
            if callable(error_handler):
                return error_handler(source_event)
            return XAIResponsesSyncClient._handle_stream_error_with_policy(
                self._client,
                source_event,
                self.error_rules,
            )

    @classmethod
    def _validate_xai_structured_schema(cls, schema: dict) -> dict:
        """Reject schema forms which xAI documents as a 400 response."""
        cls._validate_xai_schema_node(schema, path="$")
        return schema

    @classmethod
    def _validate_xai_schema_node(cls, node: Any, *, path: str) -> None:
        if isinstance(node, bool):
            raise JSONSchemaError(
                detail=(
                    f"xAI structured output rejects boolean schemas at {path}; "
                    "use an object schema instead."
                ),
            )
        if not isinstance(node, dict):
            return

        if "minContains" in node or "maxContains" in node:
            raise JSONSchemaError(
                detail=(
                    f"xAI structured output rejects minContains/maxContains at "
                    f"{path}."
                ),
            )
        if isinstance(node.get("items"), list):
            raise JSONSchemaError(
                detail=(
                    f"xAI structured output rejects an items array at {path}; "
                    "use prefixItems for tuple validation."
                ),
            )
        for keyword in ("enum", "anyOf"):
            value = node.get(keyword)
            if isinstance(value, list) and not value:
                raise JSONSchemaError(
                    detail=(
                        f"xAI structured output rejects an empty {keyword} at "
                        f"{path}."
                    ),
                )
        pattern = node.get("pattern")
        if isinstance(pattern, str) and re.search(
            r"(?<!\\)\\(?:[1-9]|[bBpP]|k<)",
            pattern,
        ):
            raise JSONSchemaError(
                detail=(
                    f"xAI structured output does not support this regex construct "
                    f"at {path}.pattern."
                ),
            )
        cls._validate_xai_schema_mapping(
            node.get("properties"),
            path=f"{path}.properties",
        )
        cls._validate_xai_schema_mapping(node.get("$defs"), path=f"{path}.$defs")
        cls._validate_xai_schema_mapping(
            node.get("dependentSchemas"),
            path=f"{path}.dependentSchemas",
        )
        for keyword in (
            "items",
            "contains",
            "not",
            "if",
            "then",
            "else",
            "propertyNames",
        ):
            value = node.get(keyword)
            if value is not None:
                cls._validate_xai_schema_node(value, path=f"{path}.{keyword}")
        additional_properties = node.get("additionalProperties")
        if isinstance(additional_properties, dict):
            cls._validate_xai_schema_node(
                additional_properties,
                path=f"{path}.additionalProperties",
            )
        for keyword in ("allOf", "anyOf", "oneOf", "prefixItems"):
            value = node.get(keyword)
            if isinstance(value, list):
                for index, item in enumerate(value):
                    cls._validate_xai_schema_node(
                        item,
                        path=f"{path}.{keyword}[{index}]",
                    )

    @classmethod
    def _validate_xai_schema_mapping(cls, value: Any, *, path: str) -> None:
        if not isinstance(value, dict):
            return
        for name, schema in value.items():
            cls._validate_xai_schema_node(schema, path=f"{path}.{name}")

    @staticmethod
    def _apply_xai_reported_cost(
        chat_response: ChatResponse,
        cost_in_usd_ticks: Optional[int],
    ) -> None:
        """Forward native exact-cost policy after ordinary finalization."""
        _usage._apply_reported_cost(chat_response, cost_in_usd_ticks)

    @staticmethod
    def _document_uploads(messages: Messages) -> tuple[DocumentPart, ...]:
        """Return PDFs that need an xAI upload rather than a public URL."""
        return tuple(
            slot.document
            for slot in _documents._prepare_pdf_slots(messages)
        )

    @staticmethod
    def _map_tools(tools: Optional[List[ToolSpec]]) -> Optional[list[dict[str, Any]]]:
        if not tools:
            return None

        for tool in tools:
            if not isinstance(tool.description, str) or not tool.description.strip():
                raise InvalidToolSchemaError(
                    detail=f"xAI function {tool.name!r} requires a description",
                )
        return _ResponsesPayloadMixin()._map_tools_to_openai_responses(tools)

    @staticmethod
    def _map_tool_choice(tool_choice: Optional[str]) -> Any:
        return _ResponsesPayloadMixin()._map_tool_choice_to_openai_responses(
            tool_choice,
        )

    @staticmethod
    def _to_xai_responses_input(
        messages: Messages,
        *,
        uploaded_document_ids: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        """Serialize a full tool round-trip without Responses server state."""
        input_items: list[dict[str, Any]] = []
        document_ids = iter(uploaded_document_ids)
        for message in messages.items:
            if isinstance(message, Prompt):
                continue
            if isinstance(message, AIMessage):
                if not message.tool_calls:
                    input_items.extend(message.to_openai_responses_input())
                    continue
                if message.content:
                    input_items.extend(
                        AIMessage(content=message.content).to_openai_responses_input(),
                    )
                for tool_call in message.tool_calls:
                    if not tool_call.call_id:
                        raise ValueError(
                            "xAI function_call history requires a non-empty call_id",
                        )
                    input_items.extend(
                        AIMessage(
                            content="",
                            tool_calls=[tool_call],
                        ).to_openai_responses_input(),
                    )
                continue
            if isinstance(message, UserMessage) and message.files:
                content: list[dict[str, Any]] = [
                    {"type": "input_text", "text": message.content},
                ]
                for part in message.files:
                    if not isinstance(part, (ImagePart, DocumentPart)):
                        raise ValueError(
                            f"xAI does not support {type(part).__name__} file input",
                        )
                    if isinstance(part, DocumentPart) and not part._is_url():
                        try:
                            file_id = next(document_ids)
                        except StopIteration as error:
                            raise ValueError(
                                "xAI document upload did not return a file id",
                            ) from error
                        content.append(
                            {"type": "input_file", "file_id": file_id},
                        )
                    else:
                        content.append(message._part_to_openai_responses(part))
                input_items.append({"role": "user", "content": content})
                continue
            input_items.extend(message.to_openai_responses_input())
        try:
            next(document_ids)
        except StopIteration:
            return input_items
        raise ValueError("xAI received unused uploaded document file ids")

    @staticmethod
    def _parse_response(
        response: dict[str, Any],
        *,
        capture_reasoning: bool = False,
    ) -> ChatResponse:
        if not isinstance(response, dict):
            raise LLMAPIClientError(
                detail="xAI Responses API returned a non-object response",
            )
        if response.get("object") != "response":
            raise LLMAPIClientError(
                detail="xAI Responses API returned an invalid response object",
            )
        if not isinstance(response.get("output"), list):
            raise LLMAPIClientError(
                detail="xAI Responses API response.output must be an array",
            )
        chat_response = ChatResponse.from_openai_responses_response(
            response,
            capture_reasoning=capture_reasoning,
        )
        if isinstance(response.get("usage"), dict):
            chat_response.usage = _usage._normalize_usage(
                response["usage"],
            )
        return chat_response


__all__ = ["XAIAdapter"]
