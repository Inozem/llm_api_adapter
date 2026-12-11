"""Native xAI Responses stream observation and compatibility facade."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, AsyncIterator, Dict, List, Optional

from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
from llm_api_adapter.adapters.openai_compatible.responses.streaming import (
    _ResponsesStreamingMixin,
)
from llm_api_adapter.adapters.base_adapter import (
    AsyncOnChunk,
    AsyncOnDelta,
    AsyncOnDone,
    AsyncOnReasoning,
    AsyncOnToolCall,
    LLMAdapterBase,
    _StreamState,
)
from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.transports import (
    SSEEvent,
    _cleanup_preserving_primary,
)
from llm_api_adapter.models.responses.chat_response import ChatResponse, Usage
from llm_api_adapter.models.messages.chat_message import Message, Messages
from llm_api_adapter.models.tools import ToolSpec

from . import usage as _usage


@dataclass(repr=False)
class _XAIStreamObservation:
    output_items: Dict[int, dict[str, Any]] = field(default_factory=dict)
    usage: Optional[dict[str, Any]] = None
    reported_cost_in_usd_ticks: Optional[int] = None
    next_output_index: int = 0


@dataclass
class XAIResponsesStreamState(_StreamState):
    """Accumulated state used to reconstruct an xAI Responses result."""

    final_response: Optional[dict[str, Any]] = None
    response_metadata: Dict[str, Any] = field(default_factory=dict)
    text_parts: list[str] = field(default_factory=list)
    output_items: Dict[int, dict[str, Any]] = field(default_factory=dict)
    usage: Optional[dict[str, Any]] = None
    reported_cost_in_usd_ticks: Optional[int] = None
    next_output_index: int = 0


def _observation(state: Any) -> _XAIStreamObservation:
    observation = getattr(state, "_xai_stream_observation", None)
    if observation is None:
        observation = _XAIStreamObservation(
            output_items=dict(getattr(state, "output_items", {})),
            usage=(
                dict(state.usage)
                if isinstance(getattr(state, "usage", None), Mapping)
                else None
            ),
            reported_cost_in_usd_ticks=getattr(
                state, "reported_cost_in_usd_ticks", None,
            ),
            next_output_index=getattr(state, "next_output_index", 0),
        )
        setattr(state, "_xai_stream_observation", observation)
    if hasattr(state, "output_items"):
        observation.output_items = dict(state.output_items)
    if hasattr(state, "usage"):
        observation.usage = (
            dict(state.usage)
            if isinstance(state.usage, Mapping)
            else None
        )
    if hasattr(state, "reported_cost_in_usd_ticks"):
        observation.reported_cost_in_usd_ticks = state.reported_cost_in_usd_ticks
    if hasattr(state, "next_output_index"):
        observation.next_output_index = state.next_output_index
    return observation


def _sync_native_usage(state: Any, observation: _XAIStreamObservation) -> None:
    if hasattr(state, "usage"):
        state.usage = (
            dict(observation.usage)
            if observation.usage is not None
            else None
        )
    if hasattr(state, "reported_cost_in_usd_ticks"):
        state.reported_cost_in_usd_ticks = observation.reported_cost_in_usd_ticks


def _sync_native_items(state: Any, observation: _XAIStreamObservation) -> None:
    if hasattr(state, "output_items"):
        state.output_items.clear()
        state.output_items.update(observation.output_items)
    if hasattr(state, "next_output_index"):
        state.next_output_index = observation.next_output_index


def _observe_native_snapshot(
    event: SSEEvent,
    state: Any,
    *,
    event_usage: Any = None,
    cost_in_usd_ticks: Any = _usage._cost_in_usd_ticks,
) -> Optional[str]:
    """Record metadata and independent native usage snapshots for one event."""
    observation = _observation(state)
    payload = event.data if isinstance(event.data, Mapping) else {}
    event_type = event.event or payload.get("type")
    response_data = payload.get("response")
    if isinstance(response_data, Mapping):
        state.response_metadata.update(response_data)

    raw_usage = (event_usage or _event_usage)(payload, response_data)
    if isinstance(raw_usage, Mapping):
        observation.usage = dict(raw_usage)
        ticks = cost_in_usd_ticks(raw_usage)
        if ticks is not None:
            observation.reported_cost_in_usd_ticks = ticks
        _sync_native_usage(state, observation)
    return event_type if isinstance(event_type, str) else None


def _record_native_event(event: SSEEvent, event_type: Optional[str], state: Any) -> None:
    """Record native complete items and authoritative terminal envelopes."""
    observation = _observation(state)
    payload = event.data if isinstance(event.data, Mapping) else {}
    response_data = payload.get("response")
    if event_type == "response.output_item.done":
        item = payload.get("item")
        if isinstance(item, Mapping):
            output_index = payload.get("output_index")
            if isinstance(output_index, int) and not isinstance(output_index, bool):
                index = output_index
                observation.next_output_index = max(
                    observation.next_output_index, index + 1,
                )
            else:
                index = observation.next_output_index
                observation.next_output_index += 1
            observation.output_items[index] = dict(item)
            _sync_native_items(state, observation)
    elif event_type in ("response.completed", "response.incomplete"):
        if isinstance(response_data, Mapping):
            state.final_response = dict(response_data)


def _event_usage(payload: Mapping[str, Any], response_data: Any) -> Any:
    return _ResponsesStreamingMixin._response_event_usage(payload, response_data)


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
    inherited_stream = OpenAICompatibleAdapter.astream_chat(self,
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
    def close_events():
        close = getattr(events, "close", None)
        if callable(close):
            close()

    with _cleanup_preserving_primary(close_events):
        yield from OpenAICompatibleAdapter._iter_provider_stream_events(self, events)

def _consume_responses_stream_event(
    self,
    event,
    state,
    *,
    on_chunk,
    on_delta,
    on_reasoning,
):
    event_type = _observe_native_snapshot(
        event,
        state,
        event_usage=self._response_event_usage,
        cost_in_usd_ticks=_usage._cost_in_usd_ticks,
    )
    _record_native_event(event, event_type, state)
    shared_event, deferred_usage_error = self._defer_reasoning_usage_error(event)
    yield from OpenAICompatibleAdapter._consume_responses_stream_event(self,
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
    event_type = _observe_native_snapshot(
        event,
        state,
        event_usage=self._response_event_usage,
        cost_in_usd_ticks=_usage._cost_in_usd_ticks,
    )
    _record_native_event(event, event_type, state)
    shared_event, deferred_usage_error = self._defer_reasoning_usage_error(event)
    async for text in OpenAICompatibleAdapter._consume_responses_stream_event_async(self,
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
        with_data = getattr(event, "with_data", None)
        if callable(with_data):
            shared_event = with_data(clean_payload)
        else:
            shared_event = SSEEvent(
                event=event.event,
                data=clean_payload,
                done=event.done,
            )
        return shared_event, error
    return event, None

def _handle_responses_reasoning_delta(
    self,
    payload,
    event_type,
    state,
    on_reasoning,
):
    if isinstance(payload, dict):
        return OpenAICompatibleAdapter._handle_responses_reasoning_delta(self,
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
        return await OpenAICompatibleAdapter._handle_responses_reasoning_delta_async(self,
            payload,
            event_type,
            state,
            on_reasoning,
        )
    return None

def _normalize_stream_usage(
    raw_usage,
    *,
    input_field,
    output_field,
):
    return _usage._normalize_usage(raw_usage)

def _finalize_responses_stream(
    self,
    state,
    *,
    capture_reasoning,
    effective_schema,
    response_model,
):
    chat_response = XAIResponsesStreamParser.finalize(
        state,
        model=self.model,
        capture_reasoning=capture_reasoning,
    )
    chat_response = self._finalize_stream_response(
        chat_response,
        reasoning_collector=state.reasoning_collector,
        effective_schema=effective_schema,
        response_model=response_model,
    )
    observation = getattr(state, "_xai_stream_observation", None)
    if observation is not None:
        self._apply_xai_reported_cost(
            chat_response,
            observation.reported_cost_in_usd_ticks,
        )
    return chat_response


def _reconstruct_native_response(
    state: Any,
    *,
    model: str,
    text_parts: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Rebuild the native EOF result from observed fields and shared text."""
    observation = _observation(state)
    output = [observation.output_items[index] for index in sorted(observation.output_items)]
    response_metadata = getattr(state, "response_metadata", {})
    if text_parts is None:
        text_parts = getattr(state, "text_parts", [])
    if text_parts and not _has_complete_text_item(output):
        output.insert(
            0,
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "".join(text_parts)}
                ],
            },
        )
    response = {
        **response_metadata,
        "object": response_metadata.get("object", "response"),
        "model": response_metadata.get("model", model),
        "output": output,
        "status": response_metadata.get("status", "completed"),
    }
    if observation.usage is not None:
        response["usage"] = observation.usage
    return response


def _native_final_response(state: Any, *, model: str) -> dict[str, Any]:
    """Return an authoritative envelope or the native natural-EOF result."""
    return getattr(state, "final_response", None) or _reconstruct_native_response(
        state, model=model,
    )


def _has_complete_text_item(output: list[dict[str, Any]]) -> bool:
    for item in output:
        if item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        if any(
            isinstance(part, Mapping)
            and part.get("type") in {"output_text", "text"}
            and isinstance(part.get("text"), str)
            for part in content
        ):
            return True
    return False


class XAIResponsesStreamParser:
    """Parse xAI Responses events without owning callbacks or generators."""

    @staticmethod
    def new_state(
        *,
        buffer_chars: Optional[int],
        capture_reasoning: bool = False,
    ) -> XAIResponsesStreamState:
        """Create a state that uses the shared chunk and usage primitives."""
        return LLMAdapterBase._create_stream_state(
            buffer_chars, capture_reasoning, state_type=XAIResponsesStreamState
        )

    @classmethod
    def consume_event(
        cls,
        event: SSEEvent,
        state: XAIResponsesStreamState,
    ) -> Optional[str]:
        """Record one event and return its visible text delta, if any."""
        event_type = _observe_native_snapshot(
            event,
            state,
            event_usage=cls._event_usage,
            cost_in_usd_ticks=cls._cost_in_usd_ticks,
        )
        payload = event.data if isinstance(event.data, Mapping) else {}
        response_data = payload.get("response")
        raw_usage = cls._event_usage(payload, response_data)
        state.usage_tracker.record(
            state.chunk_buffer,
            cls._normalize_usage(raw_usage),
        )

        if event_type == "response.output_text.delta":
            delta = payload.get("delta")
            if isinstance(delta, str) and delta:
                state.text_parts.append(delta)
                return delta
            return None

        _record_native_event(event, event_type, state)
        return None

    @classmethod
    def finalize(
        cls,
        state: XAIResponsesStreamState,
        *,
        model: str,
        capture_reasoning: bool = False,
    ) -> ChatResponse:
        """Build the shared response type from a completed or partial stream."""
        response = _native_final_response(state, model=model)
        chat_response = ChatResponse.from_openai_responses_response(
            response,
            capture_reasoning=capture_reasoning,
        )
        if isinstance(response.get("usage"), Mapping):
            chat_response.usage = cls._normalize_usage(response["usage"])
        return chat_response

    @staticmethod
    def _event_usage(payload: Mapping[str, Any], response_data: Any) -> Any:
        return _event_usage(payload, response_data)

    @staticmethod
    def _normalize_usage(raw_usage: Any) -> Optional[Usage]:
        """Forward the stable parser helper to native xAI accounting policy."""
        return _usage._normalize_usage(raw_usage)

    @staticmethod
    def _cost_in_usd_ticks(raw_usage: Mapping[str, Any]) -> Optional[int]:
        """Forward exact tick validation to native xAI accounting policy."""
        return _usage._cost_in_usd_ticks(raw_usage)

    @staticmethod
    def _token_count(value: Any) -> Optional[int]:
        """Forward count validation to native xAI accounting policy."""
        return _usage._token_count(value)

    @staticmethod
    def _record_output_item(
        payload: Mapping[str, Any],
        item: Mapping[str, Any],
        state: XAIResponsesStreamState,
    ) -> None:
        event = SSEEvent(event=None, data={**payload, "item": item})
        _record_native_event(event, "response.output_item.done", state)

    @classmethod
    def _build_response(
        cls,
        state: XAIResponsesStreamState,
        *,
        model: str,
    ) -> dict[str, Any]:
        return _reconstruct_native_response(
            state, model=model, text_parts=state.text_parts,
        )

    _has_complete_text_item = staticmethod(_has_complete_text_item)


__all__ = ["XAIResponsesStreamParser", "XAIResponsesStreamState"]
