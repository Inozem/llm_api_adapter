"""Adapter for xAI's official Responses API."""

from __future__ import annotations

import json
import re
from copy import copy
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, ClassVar, Iterator, List, Optional

from llm_api_adapter.adapters.base_adapter import (
    AsyncOnChunk,
    AsyncOnDelta,
    AsyncOnDone,
    AsyncOnReasoning,
    AsyncOnToolCall,
    LLMAdapterBase,
    OnChunk,
    OnDelta,
    OnDone,
    OnReasoning,
    OnToolCall,
)
from llm_api_adapter.adapters.structured_output import (
    validate_core_portable_schema,
)
from llm_api_adapter.errors.llm_api_error import (
    InvalidToolSchemaError,
    JSONSchemaError,
    LLMAPIClientError,
)
from llm_api_adapter.llms.transports import SSEEvent
from llm_api_adapter.models.messages.chat_message import (
    AIMessage,
    Message,
    Messages,
    Prompt,
    UserMessage,
)
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.tools import ToolSpec
from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter

from . import documents as _documents
from . import usage as _usage
from .clients import XAIResponsesAsyncClient, XAIResponsesSyncClient
from .streaming import XAIResponsesStreamParser, XAIResponsesStreamState


_PENDING_COMPLETED_REQUEST = "_xai_pending_completed_request"


@dataclass(repr=False)
class _CompletedClientBinding:
    """Bind native create and upload callables before provider-side effects."""

    client: Any = field(repr=False)
    create: Any = field(repr=False)
    upload_file: Any = field(repr=False)
    async_mode: bool = False

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    def complete(self, *, model: str, timeout: Optional[float], **parameters: Any):
        prepared = parameters.pop(_PENDING_COMPLETED_REQUEST)
        if self.async_mode:
            return self._acomplete(model=model, timeout=timeout, prepared=prepared, parameters=parameters)
        return self._complete(model=model, timeout=timeout, prepared=prepared, parameters=parameters)

    def _complete(self, *, model: str, timeout: Optional[float], prepared, parameters):
        parameters.update(prepared.parameters)
        uploaded_ids = _documents._upload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        request = _documents._materialize_responses_parameters(
            parameters,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            XAIAdapter._to_xai_responses_input,
        )
        return self.create(model=model, timeout=timeout, **request)

    async def _acomplete(self, *, model: str, timeout: Optional[float], prepared, parameters):
        parameters.update(prepared.parameters)
        uploaded_ids = await _documents._aupload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        request = _documents._materialize_responses_parameters(
            parameters,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            XAIAdapter._to_xai_responses_input,
        )
        return await self.create(model=model, timeout=timeout, **request)


@dataclass(frozen=True, repr=False)
class _PreparedResponsesRequest:
    """Provider parameters plus common finalization context for one request."""

    parameters: dict[str, Any]
    normalized_messages: Messages
    document_uploads: tuple[DocumentPart, ...]
    document_slots: tuple[_documents._PDFSlot, ...]
    effective_schema: Optional[dict]
    response_model: Optional[Any]
    capture_reasoning: bool


@dataclass(repr=False)
class XAIAdapter(OpenAICompatibleAdapter):
    """Map the shared text-chat contract to xAI's Responses API."""

    company: str = "xai"
    endpoint: str = "https://api.x.ai/v1/responses"
    base_url: ClassVar[str] = ""
    api_variant: ClassVar[Optional[str]] = None
    _client: XAIResponsesSyncClient = field(init=False, repr=False, compare=False)
    _async_client: XAIResponsesAsyncClient = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        LLMAdapterBase.__post_init__(self)
        self._client = XAIResponsesSyncClient(
            api_key=self.api_key,
            transport=self.transport,
            endpoint=self.endpoint,
        )
        self._async_client = XAIResponsesAsyncClient(
            api_key=self.api_key,
            endpoint=self.endpoint,
        )

    def _create_sync_client(self) -> _CompletedClientBinding:
        client = copy(self._client)
        return _CompletedClientBinding(
            client=client,
            create=client.create,
            upload_file=client.upload_file,
        )

    def _create_async_client(self) -> _CompletedClientBinding:
        client = copy(self._async_client)
        return _CompletedClientBinding(
            client=client,
            create=client.create,
            upload_file=client.upload_file,
            async_mode=True,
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
        del previous_response, capture_reasoning
        mapped_tools = self._map_tools(tools)
        schema = effective_schema
        if schema is not None:
            schema = self._validate_xai_structured_schema(schema)
            schema = validate_core_portable_schema(schema, provider="xai")
        params = self._build_responses_wire_params(
            input_items=[],
            instructions=None,
            tools=tools,
            normalized_tool_choice=normalized_tool_choice,
            effective_schema=schema,
        )
        if mapped_tools is not None:
            params["tools"] = mapped_tools
        if normalized_tool_choice is not None:
            params["tool_choice"] = self._map_tool_choice(normalized_tool_choice)
        return params

    def _build_chat_params(self, **kwargs: Any) -> dict[str, Any]:
        params = super()._build_chat_params(**kwargs)
        params.pop("reasoning_effort", None)
        if "max_tokens" in params:
            params["max_output_tokens"] = params.pop("max_tokens")
        reasoning_level = kwargs.get("reasoning_level")
        if reasoning_level is not None:
            provider_value = self._resolve_reasoning_level(reasoning_level).provider_value
            if isinstance(provider_value, str):
                params["reasoning"] = {"effort": provider_value}
        parallel_tool_calls = kwargs.get("parallel_tool_calls")
        if parallel_tool_calls is not None:
            params["parallel_tool_calls"] = parallel_tool_calls
        normalized_messages = kwargs["normalized_messages"]
        instructions = normalized_messages.to_openai_responses_instructions()
        invocation_parameters = (
            {"instructions": instructions}
            if instructions is not None
            else {}
        )
        params[_PENDING_COMPLETED_REQUEST] = _PreparedResponsesRequest(
            parameters=invocation_parameters,
            normalized_messages=normalized_messages,
            document_uploads=self._document_uploads(normalized_messages),
            document_slots=_documents._prepare_pdf_slots(normalized_messages),
            effective_schema=kwargs.get("effective_schema"),
            response_model=None,
            capture_reasoning=kwargs.get("capture_reasoning", False),
        )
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

    def stream_chat(
        self,
        messages: List[Message] | Messages,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        reasoning_level: Optional[str | int] = None,
        timeout_s: Optional[float] = None,
        tools: Optional[List[ToolSpec]] = None,
        tool_choice: Any = None,
        parallel_tool_calls: Optional[bool] = None,
        previous_response: Optional[ChatResponse] = None,
        json_schema: Optional[dict] = None,
        response_model: Optional[Any] = None,
        on_delta: Optional[OnDelta] = None,
        on_tool_call: Optional[OnToolCall] = None,
        on_done: Optional[OnDone] = None,
        buffer_chars: Optional[int] = None,
        on_chunk: Optional[OnChunk] = None,
        *,
        capture_reasoning: bool = False,
        on_reasoning: Optional[OnReasoning] = None,
    ) -> Iterator[str]:
        """Stream visible Responses text through the shared sync lifecycle."""
        prepared = self._prepare_responses_parameters(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_level=reasoning_level,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            previous_response=previous_response,
            json_schema=json_schema,
            response_model=response_model,
            capture_reasoning=capture_reasoning,
        )
        state = XAIResponsesStreamParser.new_state(
            buffer_chars=buffer_chars,
            capture_reasoning=prepared.capture_reasoning,
        )
        parameters = self._materialize_responses_parameters(
            prepared,
            self._upload_document_parts(prepared.document_uploads, timeout_s),
        )
        events = self._client.stream(
            model=self.model,
            timeout=timeout_s,
            **parameters,
        )
        yield from self._run_sync_stream(
            events,
            state,
            consume_event=self._consume_stream_event,
            finalize_response=self._finalize_stream,
            effective_schema=prepared.effective_schema,
            response_model=prepared.response_model,
            on_delta=on_delta,
            on_tool_call=on_tool_call,
            on_done=on_done,
            on_chunk=on_chunk,
            capture_reasoning=prepared.capture_reasoning,
            on_reasoning=on_reasoning,
        )

    async def astream_chat(
        self,
        messages: List[Message] | Messages,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        reasoning_level: Optional[str | int] = None,
        timeout_s: Optional[float] = None,
        tools: Optional[List[ToolSpec]] = None,
        tool_choice: Any = None,
        parallel_tool_calls: Optional[bool] = None,
        previous_response: Optional[ChatResponse] = None,
        json_schema: Optional[dict] = None,
        response_model: Optional[Any] = None,
        on_delta: Optional[AsyncOnDelta] = None,
        on_tool_call: Optional[AsyncOnToolCall] = None,
        on_done: Optional[AsyncOnDone] = None,
        buffer_chars: Optional[int] = None,
        on_chunk: Optional[AsyncOnChunk] = None,
        *,
        capture_reasoning: bool = False,
        on_reasoning: Optional[AsyncOnReasoning] = None,
    ) -> AsyncIterator[str]:
        """Stream visible Responses text through the shared async lifecycle."""
        prepared = self._prepare_responses_parameters(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_level=reasoning_level,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            previous_response=previous_response,
            json_schema=json_schema,
            response_model=response_model,
            capture_reasoning=capture_reasoning,
        )
        state = XAIResponsesStreamParser.new_state(
            buffer_chars=buffer_chars,
            capture_reasoning=prepared.capture_reasoning,
        )
        parameters = self._materialize_responses_parameters(
            prepared,
            await self._aupload_document_parts(
                prepared.document_uploads,
                timeout_s,
            ),
        )
        events = self._async_client.stream(
            model=self.model,
            timeout=timeout_s,
            **parameters,
        )
        async for text in self._run_async_stream(
            events,
            state,
            consume_event=self._consume_stream_event_async,
            finalize_response=self._finalize_stream,
            effective_schema=prepared.effective_schema,
            response_model=prepared.response_model,
            on_delta=on_delta,
            on_tool_call=on_tool_call,
            on_done=on_done,
            on_chunk=on_chunk,
            capture_reasoning=prepared.capture_reasoning,
            on_reasoning=on_reasoning,
        ):
            yield text

    def _prepare_responses_parameters(
        self,
        *,
        messages: List[Message] | Messages,
        max_tokens: Optional[int],
        temperature: float,
        top_p: float,
        reasoning_level: Optional[str | int],
        tools: Optional[List[ToolSpec]],
        tool_choice: Any,
        parallel_tool_calls: Optional[bool],
        previous_response: Optional[ChatResponse],
        json_schema: Optional[dict],
        response_model: Optional[Any],
        capture_reasoning: bool,
    ) -> _PreparedResponsesRequest:
        # ``previous_response`` is an optional provider-specific optimization.
        # xAI server-side continuation is intentionally not exposed by this
        # package, so retain the shared API shape and use the supplied messages.
        del previous_response
        temperature, top_p = self._validate_sampling_parameters(temperature, top_p)
        request_context = self._prepare_chat_request(
            messages,
            tools,
            tool_choice,
            json_schema,
            response_model,
        )
        normalized_messages = request_context.normalized_messages

        parameters: dict[str, Any] = {
            "max_output_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "tools": self._map_tools(tools),
            "tool_choice": self._map_tool_choice(
                request_context.normalized_tool_choice,
            ),
            "parallel_tool_calls": parallel_tool_calls,
        }
        if request_context.effective_schema is not None:
            schema = self._validate_xai_structured_schema(
                request_context.effective_schema,
            )
            schema = validate_core_portable_schema(schema, provider="xai")
            parameters["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "response",
                    "schema": schema,
                    "strict": True,
                }
            }
        if reasoning_level is not None:
            provider_value = self._resolve_reasoning_level(
                reasoning_level,
            ).provider_value
            if isinstance(provider_value, str):
                parameters["reasoning"] = {"effort": provider_value}
        instructions = normalized_messages.to_openai_responses_instructions()
        if instructions is not None:
            parameters["instructions"] = instructions
        return _PreparedResponsesRequest(
            parameters={
                key: value for key, value in parameters.items() if value is not None
            },
            normalized_messages=normalized_messages,
            document_uploads=self._document_uploads(normalized_messages),
            document_slots=_documents._prepare_pdf_slots(normalized_messages),
            effective_schema=request_context.effective_schema,
            response_model=response_model,
            capture_reasoning=capture_reasoning,
        )

    def _consume_stream_event(
        self,
        event: SSEEvent,
        state: XAIResponsesStreamState,
        *,
        on_chunk: Optional[OnChunk],
        on_delta: Optional[OnDelta],
        on_reasoning: Optional[OnReasoning],
    ) -> Iterator[str]:
        self._record_xai_reasoning_event(
            event,
            state,
            on_reasoning=on_reasoning,
        )
        delta = XAIResponsesStreamParser.consume_event(event, state)
        if delta is not None:
            yield from self._emit_stream_chunks(
                state.chunk_buffer.add(delta),
                on_chunk,
                on_delta,
            )

    async def _consume_stream_event_async(
        self,
        event: SSEEvent,
        state: XAIResponsesStreamState,
        *,
        on_chunk: Optional[AsyncOnChunk],
        on_delta: Optional[AsyncOnDelta],
        on_reasoning: Optional[AsyncOnReasoning],
    ) -> AsyncIterator[str]:
        await self._record_xai_reasoning_event_async(
            event,
            state,
            on_reasoning=on_reasoning,
        )
        delta = XAIResponsesStreamParser.consume_event(event, state)
        if delta is not None:
            async for text in self._emit_async_stream_chunks(
                state.chunk_buffer.add(delta),
                on_chunk,
                on_delta,
            ):
                yield text

    def _finalize_stream(
        self,
        state: XAIResponsesStreamState,
        *,
        capture_reasoning: bool,
        effective_schema: Optional[dict],
        response_model: Optional[Any],
    ) -> ChatResponse:
        chat_response = self._finalize_stream_response(
            XAIResponsesStreamParser.finalize(
                state,
                model=self.model,
                capture_reasoning=capture_reasoning,
            ),
            reasoning_collector=state.reasoning_collector,
            effective_schema=effective_schema,
            response_model=response_model,
        )
        self._apply_xai_reported_cost(
            chat_response,
            state.reported_cost_in_usd_ticks,
        )
        return chat_response

    def _finalize_xai_chat_response(
        self,
        response: dict[str, Any],
        *,
        effective_schema: Optional[dict],
        response_model: Optional[Any],
        capture_reasoning: bool,
    ) -> ChatResponse:
        """Parse, normalize and price one non-streaming xAI response."""
        chat_response = self._finalize_chat_response(
            self._parse_response(response, capture_reasoning=capture_reasoning),
            effective_schema=effective_schema,
            response_model=response_model,
        )
        self._apply_xai_reported_cost(
            chat_response,
            self._reported_cost_in_usd_ticks(response),
        )
        return chat_response

    def _record_xai_reasoning_event(
        self,
        event: SSEEvent,
        state: XAIResponsesStreamState,
        *,
        on_reasoning: Optional[OnReasoning],
    ) -> None:
        if state.reasoning_collector is None or state.reasoning_response is None:
            return
        reasoning = self._xai_reasoning_delta(event)
        if reasoning is None:
            return
        text, kind = reasoning
        self._record_reasoning_event(
            state.reasoning_response,
            state.reasoning_collector,
            text,
            capture_reasoning=True,
            kind=kind,
            on_reasoning=on_reasoning,
        )

    async def _record_xai_reasoning_event_async(
        self,
        event: SSEEvent,
        state: XAIResponsesStreamState,
        *,
        on_reasoning: Optional[AsyncOnReasoning],
    ) -> None:
        if state.reasoning_collector is None or state.reasoning_response is None:
            return
        reasoning = self._xai_reasoning_delta(event)
        if reasoning is None:
            return
        text, kind = reasoning
        await self._record_async_reasoning_event(
            state.reasoning_response,
            state.reasoning_collector,
            text,
            capture_reasoning=True,
            kind=kind,
            on_reasoning=on_reasoning,
        )

    @staticmethod
    def _xai_reasoning_delta(event: SSEEvent) -> Optional[tuple[str, str]]:
        payload = event.data if isinstance(event.data, dict) else {}
        event_type = event.event or payload.get("type")
        if event_type not in {
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
        }:
            return None
        delta = payload.get("delta")
        if not isinstance(delta, str) or not delta:
            return None
        kind = (
            "summary"
            if event_type == "response.reasoning_summary_text.delta"
            else "content"
        )
        return delta, kind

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
    def _reported_cost_in_usd_ticks(response: dict[str, Any]) -> Optional[int]:
        return _usage._reported_cost_in_usd_ticks(response)

    @staticmethod
    def _apply_xai_reported_cost(
        chat_response: ChatResponse,
        cost_in_usd_ticks: Optional[int],
    ) -> None:
        """Forward native exact-cost policy after ordinary finalization."""
        _usage._apply_reported_cost(chat_response, cost_in_usd_ticks)

    def _materialize_responses_parameters(
        self,
        prepared: _PreparedResponsesRequest,
        uploaded_document_ids: tuple[str, ...],
    ) -> dict[str, Any]:
        """Add request-specific file IDs after uploading private PDF bytes."""
        return _documents._materialize_responses_parameters(
            prepared.parameters,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_document_ids,
            self._to_xai_responses_input,
        )

    def _upload_document_parts(
        self,
        documents: tuple[DocumentPart, ...],
        timeout_s: Optional[float],
    ) -> tuple[str, ...]:
        """Upload byte-backed PDFs with a bounded xAI-owned lifecycle."""
        return _documents._upload_pdf_slots(
            documents,
            self._client.upload_file,
            timeout_s,
        )

    async def _aupload_document_parts(
        self,
        documents: tuple[DocumentPart, ...],
        timeout_s: Optional[float],
    ) -> tuple[str, ...]:
        """Async counterpart of :meth:`_upload_document_parts`."""
        return await _documents._aupload_pdf_slots(
            documents,
            self._async_client.upload_file,
            timeout_s,
        )

    @staticmethod
    def _document_uploads(messages: Messages) -> tuple[DocumentPart, ...]:
        """Return PDFs that need an xAI upload rather than a public URL."""
        return tuple(
            slot.document
            for slot in _documents._prepare_pdf_slots(messages)
        )

    @staticmethod
    def _document_upload_content(document: DocumentPart) -> bytes:
        return _documents._document_upload_content(document)

    @staticmethod
    def _map_tools(tools: Optional[List[ToolSpec]]) -> Optional[list[dict[str, Any]]]:
        if not tools:
            return None

        mapped_tools: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool.description, str) or not tool.description.strip():
                raise InvalidToolSchemaError(
                    detail=f"xAI function {tool.name!r} requires a description",
                )
            mapped_tools.append(
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.json_schema,
                }
            )
        return mapped_tools

    @staticmethod
    def _map_tool_choice(tool_choice: Optional[str]) -> Any:
        if tool_choice is None:
            return None
        if tool_choice in {"auto", "none"}:
            return tool_choice
        if tool_choice == "any":
            return "required"
        return {"type": "function", "name": tool_choice}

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
                if message.content:
                    input_items.append(
                        {"role": "assistant", "content": message.content},
                    )
                for tool_call in message.tool_calls or []:
                    if not tool_call.call_id:
                        raise ValueError(
                            "xAI function_call history requires a non-empty call_id",
                        )
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call.call_id,
                            "name": tool_call.name,
                            "arguments": json.dumps(
                                tool_call.arguments,
                                ensure_ascii=False,
                            ),
                        }
                )
                continue
            if isinstance(message, UserMessage) and message.files:
                content: list[dict[str, Any]] = [
                    {"type": "input_text", "text": message.content},
                ]
                for part in message.files:
                    if isinstance(part, ImagePart):
                        image_url = part.url if part._is_url() else part._to_data_uri()
                        content.append(
                            {"type": "input_image", "image_url": image_url},
                        )
                    elif isinstance(part, DocumentPart):
                        if part._is_url():
                            content.append(
                                {"type": "input_file", "file_url": part.url},
                            )
                        else:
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
                        raise ValueError(
                            f"xAI does not support {type(part).__name__} file input",
                        )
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
            chat_response.usage = XAIResponsesStreamParser._normalize_usage(
                response["usage"],
            )
        return chat_response


__all__ = ["XAIAdapter"]
