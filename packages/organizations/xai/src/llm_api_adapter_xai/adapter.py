"""Adapter for xAI's official Responses API."""

from __future__ import annotations

import json
import re
import sys
from copy import copy
from dataclasses import dataclass, field
from collections.abc import Mapping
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
from .streaming import XAIResponsesStreamParser
from . import streaming as _streaming


_PENDING_COMPLETED_REQUEST = "_xai_pending_completed_request"


@dataclass(repr=False)
class _RequestClientBinding:
    """Bind native request callables before provider-side effects."""

    client: Any = field(repr=False)
    create: Any = field(repr=False)
    upload_file: Any = field(repr=False)
    stream_source: Any = field(default=None, repr=False)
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

    def stream(self, *, model: str, timeout: Optional[float] = None, **parameters: Any):
        prepared = parameters.pop(_PENDING_COMPLETED_REQUEST)
        if self.async_mode:
            return self._astream(
                model=model,
                timeout=timeout,
                prepared=prepared,
                parameters=parameters,
            )
        return self._stream(
            model=model,
            timeout=timeout,
            prepared=prepared,
            parameters=parameters,
        )

    def _stream(self, *, model: str, timeout: Optional[float], prepared, parameters):
        def events():
            source = None
            try:
                request = self._materialize_stream_request(prepared, parameters, timeout)
                source = self.stream_source(model=model, timeout=timeout, **request)
                for event in source:
                    yield _BoundNativeStreamEvent(
                        event,
                        self.client._handle_stream_error,
                    )
            except BaseException:
                self._close_source(source, suppress=True)
                raise
            else:
                self._close_source(source, suppress=False)

        return events()

    def _astream(self, *, model: str, timeout: Optional[float], prepared, parameters):
        async def events():
            source = None
            try:
                request = await self._amaterialize_stream_request(
                    prepared,
                    parameters,
                    timeout,
                )
                source = self.stream_source(model=model, timeout=timeout, **request)
                async for event in source:
                    yield _BoundNativeStreamEvent(
                        event,
                        self.client._handle_stream_error,
                    )
            except BaseException:
                await self._aclose_source(source, suppress=True)
                raise
            else:
                await self._aclose_source(source, suppress=False)

        return events()

    @staticmethod
    def _stream_parameters(prepared, parameters):
        request = dict(parameters)
        request.update(prepared.parameters)
        request.pop("reasoning_effort", None)
        if "max_tokens" in request:
            request["max_output_tokens"] = request.pop("max_tokens")
        return request

    def _materialize_stream_request(self, prepared, parameters, timeout):
        request = self._stream_parameters(prepared, parameters)
        uploaded_ids = _documents._upload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        return _documents._materialize_responses_parameters(
            request,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            XAIAdapter._to_xai_responses_input,
        )

    async def _amaterialize_stream_request(self, prepared, parameters, timeout):
        request = self._stream_parameters(prepared, parameters)
        uploaded_ids = await _documents._aupload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        return _documents._materialize_responses_parameters(
            request,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            XAIAdapter._to_xai_responses_input,
        )

    @staticmethod
    def _close_source(source, *, suppress):
        close = getattr(source, "close", None)
        if not callable(close):
            return
        try:
            close()
        except BaseException:
            if not suppress:
                raise

    @staticmethod
    async def _aclose_source(source, *, suppress):
        close = getattr(source, "aclose", None)
        if not callable(close):
            return
        try:
            await close()
        except BaseException:
            if not suppress:
                raise


@dataclass(frozen=True, repr=False)
class _BoundNativeStreamEvent:
    """Carry invocation-local error policy beside an otherwise native event."""

    source_event: Any = field(repr=False)
    error_handler: Any = field(repr=False)

    @property
    def event(self):
        return self.source_event.event

    @property
    def data(self):
        return self.source_event.data

    @property
    def done(self):
        return self.source_event.done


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

    def _create_sync_client(self) -> _RequestClientBinding:
        client = copy(self._client)
        return _RequestClientBinding(
            client=client,
            create=client.create,
            upload_file=client.upload_file,
            stream_source=client.stream,
        )

    def _create_async_client(self) -> _RequestClientBinding:
        client = copy(self._async_client)
        return _RequestClientBinding(
            client=client,
            create=client.create,
            upload_file=client.upload_file,
            stream_source=client.stream,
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
        prepared = _PreparedResponsesRequest(
            parameters={},
            normalized_messages=normalized_messages,
            document_uploads=(),
            document_slots=(),
            effective_schema=effective_schema,
            response_model=None,
            capture_reasoning=False,
        )
        params[_PENDING_COMPLETED_REQUEST] = prepared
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
        document_slots = _documents._prepare_pdf_slots(normalized_messages)
        invocation_parameters = (
            {"instructions": instructions}
            if instructions is not None
            else {}
        )
        params[_PENDING_COMPLETED_REQUEST] = _PreparedResponsesRequest(
            parameters=invocation_parameters,
            normalized_messages=normalized_messages,
            document_uploads=tuple(slot.document for slot in document_slots),
            document_slots=document_slots,
            effective_schema=kwargs.get("effective_schema"),
            response_model=None,
            capture_reasoning=kwargs.get("capture_reasoning", False),
        )
        return params

    def _build_stream_params(self, **kwargs: Any) -> dict[str, Any]:
        params = super()._build_stream_params(**kwargs)
        params.pop("reasoning_effort", None)
        reasoning_level = kwargs.get("reasoning_level")
        if reasoning_level is not None:
            provider_value = self._resolve_reasoning_level(reasoning_level).provider_value
            if isinstance(provider_value, str):
                params["reasoning"] = {"effort": provider_value}
        parallel_tool_calls = kwargs.get("parallel_tool_calls")
        if parallel_tool_calls is not None:
            params["parallel_tool_calls"] = parallel_tool_calls
        prepared = params.get(_PENDING_COMPLETED_REQUEST)
        if prepared is not None:
            instructions = prepared.normalized_messages.to_openai_responses_instructions()
            if instructions is not None:
                params["instructions"] = instructions
            document_slots = _documents._prepare_pdf_slots(
                prepared.normalized_messages,
            )
            params[_PENDING_COMPLETED_REQUEST] = _PreparedResponsesRequest(
                parameters=prepared.parameters,
                normalized_messages=prepared.normalized_messages,
                document_uploads=tuple(slot.document for slot in document_slots),
                document_slots=document_slots,
                effective_schema=prepared.effective_schema,
                response_model=prepared.response_model,
                capture_reasoning=prepared.capture_reasoning,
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
        """Expose native async iteration while delegating execution to Core."""
        inherited_stream = super().astream_chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_level=reasoning_level,
            timeout_s=timeout_s,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            previous_response=previous_response,
            json_schema=json_schema,
            response_model=response_model,
            on_delta=on_delta,
            on_tool_call=on_tool_call,
            on_done=on_done,
            buffer_chars=buffer_chars,
            on_chunk=on_chunk,
            capture_reasoning=capture_reasoning,
            on_reasoning=on_reasoning,
        )
        try:
            async for text in inherited_stream:
                yield text
        finally:
            close = getattr(inherited_stream, "aclose", None)
            if callable(close):
                active_error = sys.exc_info()[0] is not None
                try:
                    await close()
                except BaseException:
                    if not active_error:
                        raise

    def _iter_provider_stream_events(self, events):
        try:
            yield from super()._iter_provider_stream_events(events)
        finally:
            active_error = sys.exc_info()[0] is not None
            _RequestClientBinding._close_source(events, suppress=active_error)

    def _consume_responses_stream_event(
        self,
        event,
        state,
        *,
        on_chunk,
        on_delta,
        on_reasoning,
    ):
        event_type = _streaming._observe_native_snapshot(
            event,
            state,
            event_usage=self._response_event_usage,
            cost_in_usd_ticks=_usage._cost_in_usd_ticks,
        )
        _streaming._record_native_event(event, event_type, state)
        shared_event, deferred_usage_error = self._defer_reasoning_usage_error(event)
        yield from super()._consume_responses_stream_event(
            shared_event,
            state,
            on_chunk=on_chunk,
            on_delta=on_delta,
            on_reasoning=on_reasoning,
        )
        if deferred_usage_error is not None:
            raise deferred_usage_error

    async def _consume_responses_stream_event_async(
        self,
        event,
        state,
        *,
        on_chunk,
        on_delta,
        on_reasoning,
    ):
        event_type = _streaming._observe_native_snapshot(
            event,
            state,
            event_usage=self._response_event_usage,
            cost_in_usd_ticks=_usage._cost_in_usd_ticks,
        )
        _streaming._record_native_event(event, event_type, state)
        shared_event, deferred_usage_error = self._defer_reasoning_usage_error(event)
        async for text in super()._consume_responses_stream_event_async(
            shared_event,
            state,
            on_chunk=on_chunk,
            on_delta=on_delta,
            on_reasoning=on_reasoning,
        ):
            yield text
        if deferred_usage_error is not None:
            raise deferred_usage_error

    def _defer_reasoning_usage_error(self, event):
        payload = event.data if isinstance(event.data, dict) else None
        if payload is None:
            return event, None
        event_type = event.event or payload.get("type")
        if event_type not in {
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
        }:
            return event, None
        response_data = payload.get("response")
        try:
            _usage._normalize_usage(
                self._response_event_usage(payload, response_data),
            )
        except LLMAPIClientError as error:
            clean_payload = dict(payload)
            clean_payload.pop("usage", None)
            if isinstance(response_data, Mapping):
                clean_response = dict(response_data)
                clean_response.pop("usage", None)
                clean_payload["response"] = clean_response
            source_event = getattr(event, "source_event", event)
            clean_event = SSEEvent(
                event=source_event.event,
                data=clean_payload,
                done=source_event.done,
            )
            return (
                _BoundNativeStreamEvent(
                    clean_event,
                    getattr(event, "error_handler", None),
                ),
                error,
            )
        return event, None

    def _handle_responses_reasoning_delta(
        self,
        payload,
        event_type,
        state,
        on_reasoning,
    ):
        if isinstance(payload, dict):
            return super()._handle_responses_reasoning_delta(
                payload,
                event_type,
                state,
                on_reasoning,
            )
        return None

    async def _handle_responses_reasoning_delta_async(
        self,
        payload,
        event_type,
        state,
        on_reasoning,
    ):
        if isinstance(payload, dict):
            return await super()._handle_responses_reasoning_delta_async(
                payload,
                event_type,
                state,
                on_reasoning,
            )
        return None

    @staticmethod
    def _normalize_stream_usage(
        raw_usage,
        *,
        input_field,
        output_field,
    ):
        return _usage._normalize_usage(raw_usage)

    def _validate_responses_stream_event(self, event):
        payload = event.data if isinstance(event.data, Mapping) else {}
        event_type = event.event or payload.get("type")
        if event_type == "response.failed":
            error_handler = getattr(event, "error_handler", None)
            source_event = getattr(event, "source_event", event)
            if callable(error_handler):
                return error_handler(source_event)
            return self._client._handle_stream_error(source_event)

    def _finalize_responses_stream(
        self,
        state,
        *,
        capture_reasoning,
        effective_schema,
        response_model,
    ):
        response = _streaming._native_final_response(state, model=self.model)
        chat_response = XAIResponsesStreamParser.finalize(
            state,
            model=self.model,
            capture_reasoning=capture_reasoning,
        )
        _usage._attach_reported_cost_receipt(chat_response, response)
        try:
            chat_response = self._finalize_stream_response(
                chat_response,
                reasoning_collector=state.reasoning_collector,
                effective_schema=effective_schema,
                response_model=response_model,
            )
        finally:
            _usage._pop_reported_cost_receipt(chat_response)
        observation = getattr(state, "_xai_stream_observation", None)
        if observation is not None:
            self._apply_xai_reported_cost(
                chat_response,
                observation.reported_cost_in_usd_ticks,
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
