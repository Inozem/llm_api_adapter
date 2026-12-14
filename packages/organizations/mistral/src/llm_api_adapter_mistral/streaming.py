"""Mistral Responses stream orchestration and OCR-aware finalization."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterator, List, Optional

from llm_api_adapter.adapters.openai_compatible.responses.streaming import _ResponsesStreamState
from llm_api_adapter.adapters.base_adapter import (
    AsyncOnChunk,
    AsyncOnDelta,
    AsyncOnDone,
    AsyncOnReasoning,
    AsyncOnToolCall,
    OnChunk,
    OnDelta,
    OnDone,
    OnReasoning,
    OnToolCall,
    _ChatRequestContext,
)
from llm_api_adapter.models.messages.chat_message import Message, Messages
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.tools import ToolSpec

from . import attachments

if TYPE_CHECKING:
    from .adapter import MistralAdapter


def _finalize_response(
    adapter: MistralAdapter,
    current: _ResponsesStreamState,
    *,
    operations: tuple[attachments.PreparedOCROperation, ...],
    capture_reasoning: bool,
    effective_schema: Optional[dict],
    response_model: Optional[Any],
) -> ChatResponse:
    # Keep the native Responses finalizer selected after Mistral in the MRO.
    from .adapter import MistralAdapter

    response = super(MistralAdapter, adapter)._finalize_responses_stream(
        current,
        capture_reasoning=capture_reasoning,
        effective_schema=effective_schema,
        response_model=response_model,
    )
    adapter._apply_ocr_costs(response, operations)
    return response


def _prepare_stream(
    adapter: MistralAdapter,
    context: _ChatRequestContext,
    prepared: attachments.PreparedDocuments,
    *,
    max_tokens: Optional[int],
    temperature: float,
    top_p: float,
    reasoning_level: Optional[str | int],
    tools: Optional[list[ToolSpec]],
    parallel_tool_calls: Optional[bool],
    previous_response: Optional[ChatResponse],
    capture_reasoning: bool,
) -> dict[str, Any]:
    params = adapter._build_stream_params(
        normalized_messages=prepared.messages,
        use_responses_api=True,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        reasoning_level=reasoning_level,
        tools=tools,
        normalized_tool_choice=context.normalized_tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        previous_response=previous_response,
        effective_schema=context.effective_schema,
        capture_reasoning=capture_reasoning,
    )
    params["endpoint"] = adapter.endpoint
    return params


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
    adapter = self
    temperature, top_p = adapter._validate_sampling_parameters(temperature, top_p)
    context = adapter._prepare_chat_request(messages, tools, tool_choice, json_schema, response_model)
    reasoning_level = adapter._resolve_protocol_reasoning_effort(reasoning_level)
    state = adapter._create_stream_state(buffer_chars, capture_reasoning, state_type=_ResponsesStreamState)
    prepared = adapter._prepare_document_messages(messages, timeout_s)
    client = adapter._create_sync_client()
    params = _prepare_stream(
        adapter, context, prepared,
        max_tokens=max_tokens, temperature=temperature, top_p=top_p,
        reasoning_level=reasoning_level, tools=tools,
        parallel_tool_calls=parallel_tool_calls, previous_response=previous_response,
        capture_reasoning=capture_reasoning,
    )
    events = client._generate_stream({
        "timeout": timeout_s,
        "kwargs": params,
        "use_responses_api": True,
    })

    finalize_response = partial(
        _finalize_response, adapter, operations=prepared.ocr_operations
    )

    yield from adapter._run_sync_stream(
        events, state, consume_event=adapter._consume_responses_stream_event,
        finalize_response=finalize_response, effective_schema=context.effective_schema,
        response_model=response_model, on_delta=on_delta, on_tool_call=on_tool_call,
        on_done=on_done, on_chunk=on_chunk, capture_reasoning=capture_reasoning,
        on_reasoning=on_reasoning,
    )


async def astream_chat(
    self,
    messages: List[Message] | Messages,
    max_tokens: Optional[int],
    temperature: float,
    top_p: float,
    reasoning_level: Optional[str | int],
    timeout_s: Optional[float],
    tools: Optional[List[ToolSpec]],
    tool_choice: Any,
    parallel_tool_calls: Optional[bool],
    previous_response: Optional[ChatResponse],
    json_schema: Optional[dict],
    response_model: Optional[Any],
    on_delta: Optional[AsyncOnDelta],
    on_tool_call: Optional[AsyncOnToolCall],
    on_done: Optional[AsyncOnDone],
    buffer_chars: Optional[int],
    on_chunk: Optional[AsyncOnChunk],
    *,
    capture_reasoning: bool,
    on_reasoning: Optional[AsyncOnReasoning],
) -> AsyncIterator[str]:
    adapter = self
    temperature, top_p = adapter._validate_sampling_parameters(temperature, top_p)
    context = adapter._prepare_chat_request(messages, tools, tool_choice, json_schema, response_model)
    reasoning_level = adapter._resolve_protocol_reasoning_effort(reasoning_level)
    state = adapter._create_stream_state(buffer_chars, capture_reasoning, state_type=_ResponsesStreamState)
    prepared = await adapter._prepare_document_messages_async(messages, timeout_s)
    client = adapter._create_async_client()
    params = _prepare_stream(
        adapter, context, prepared,
        max_tokens=max_tokens, temperature=temperature, top_p=top_p,
        reasoning_level=reasoning_level, tools=tools,
        parallel_tool_calls=parallel_tool_calls, previous_response=previous_response,
        capture_reasoning=capture_reasoning,
    )
    events = client._generate_stream({
        "timeout": timeout_s,
        "kwargs": params,
        "use_responses_api": True,
    })

    finalize_response = partial(
        _finalize_response, adapter, operations=prepared.ocr_operations
    )

    async with adapter._closing_async_source(events):
        async for text in adapter._run_async_stream(
            events, state, consume_event=adapter._consume_responses_stream_event_async,
            finalize_response=finalize_response, effective_schema=context.effective_schema,
            response_model=response_model, on_delta=on_delta, on_tool_call=on_tool_call,
            on_done=on_done, on_chunk=on_chunk, capture_reasoning=capture_reasoning,
            on_reasoning=on_reasoning,
        ):
            yield text
