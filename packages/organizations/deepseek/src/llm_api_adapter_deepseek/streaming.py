"""DeepSeek Responses SSE parsing and terminal-state validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Iterator, Mapping, Optional

from llm_api_adapter.adapters.openai_compatible.common.usage import _token_count
from llm_api_adapter.adapters.openai_compatible.responses.streaming import (
    _ResponsesStreamingMixin,
)
from llm_api_adapter.adapters.base_adapter import (
    AsyncOnChunk,
    AsyncOnDelta,
    AsyncOnReasoning,
    LLMAdapterBase,
    OnChunk,
    OnDelta,
    OnReasoning,
    _StreamState,
)
from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.transports import SSEEvent
from llm_api_adapter.models.responses.chat_response import ChatResponse, Usage
from .reasoning import store_reasoning_replay


def normalize_deepseek_usage(raw_usage: Any) -> Optional[Usage]:
    if not isinstance(raw_usage, Mapping):
        return None

    input_tokens = raw_usage.get("input_tokens")
    output_tokens = raw_usage.get("output_tokens")
    total_tokens = raw_usage.get("total_tokens")
    counts = (input_tokens, output_tokens, total_tokens)
    if any(value is not None and _token_count(value) is None for value in counts):
        return None
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    if input_tokens is not None and output_tokens is not None:
        exact_total = input_tokens + output_tokens
        if total_tokens is not None and total_tokens != exact_total:
            return None
        total_tokens = exact_total
    cached_tokens = None
    input_details = raw_usage.get("input_tokens_details")
    if input_details is not None:
        if not isinstance(input_details, Mapping):
            return None
        if "cached_tokens" in input_details:
            cached_tokens = input_details.get("cached_tokens")
            if cached_tokens is not None and _token_count(cached_tokens) is None:
                return None
            if (
                cached_tokens is not None
                and input_tokens is not None
                and cached_tokens > input_tokens
            ):
                return None
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
    )


@dataclass
class DeepSeekResponsesStreamState(_StreamState):
    """Request-local state used to reconstruct one DeepSeek response."""

    final_response: Optional[dict[str, Any]] = None
    response_metadata: dict[str, Any] = field(default_factory=dict)
    text_parts: list[str] = field(default_factory=list)
    output_items: dict[int, dict[str, Any]] = field(default_factory=dict)
    output_item_indexes: dict[str, int] = field(default_factory=dict)
    function_argument_parts: dict[int, list[str]] = field(default_factory=dict)
    terminal_event: Optional[str] = None
    terminal_detail: Optional[str] = None
    terminal_payload: Optional[Mapping[str, Any]] = None
    terminal_error_handler: Optional[Callable[..., None]] = field(
        default=None,
        repr=False,
    )
    usage: Optional[Usage] = None
    raw_usage: Optional[dict[str, Any]] = None
    next_output_index: int = 0


def _stream_event_type(event: Any) -> Any:
    payload = getattr(event, "data", None)
    return getattr(event, "event", None) or (
        payload.get("type") if isinstance(payload, Mapping) else None
    )


def _consume_stream_event(
    self,
    event: Any,
    state: DeepSeekResponsesStreamState,
    *,
    on_chunk: Optional[OnChunk],
    on_delta: Optional[OnDelta],
    on_reasoning: Optional[OnReasoning],
) -> Iterator[str]:
    event_type = self._stream_event_type(event)
    if state.terminal_event is not None or not isinstance(event_type, str):
        return
    self._record_deepseek_reasoning_event(
        event,
        state,
        on_reasoning=on_reasoning,
    )
    delta = DeepSeekResponsesStreamParser.consume_event(
        event,
        state,
        record_text_delta=event_type != "response.output_text.delta",
    )
    if delta is not None and event_type == "response.output_text.delta":
        yield from self._responses_stream_parent._consume_responses_stream_event(
            SSEEvent(
                event=event_type,
                data={"type": event_type, "delta": delta},
            ),
            state,
            on_chunk=on_chunk,
            on_delta=on_delta,
            on_reasoning=None,
        )
    elif delta is not None:
        yield from self._emit_stream_chunks(
            state.chunk_buffer.add(delta), on_chunk, on_delta,
        )


async def _consume_stream_event_async(
    self,
    event: Any,
    state: DeepSeekResponsesStreamState,
    *,
    on_chunk: Optional[AsyncOnChunk],
    on_delta: Optional[AsyncOnDelta],
    on_reasoning: Optional[AsyncOnReasoning],
) -> AsyncIterator[str]:
    event_type = self._stream_event_type(event)
    if state.terminal_event is not None or not isinstance(event_type, str):
        return
    await self._record_deepseek_reasoning_event_async(
        event,
        state,
        on_reasoning=on_reasoning,
    )
    delta = DeepSeekResponsesStreamParser.consume_event(
        event,
        state,
        record_text_delta=event_type != "response.output_text.delta",
    )
    if delta is not None and event_type == "response.output_text.delta":
        async for text in self._responses_stream_parent._consume_responses_stream_event_async(
            SSEEvent(
                event=event_type,
                data={"type": event_type, "delta": delta},
            ),
            state,
            on_chunk=on_chunk,
            on_delta=on_delta,
            on_reasoning=None,
        ):
            yield text
    elif delta is not None:
        async for text in self._emit_async_stream_chunks(
            state.chunk_buffer.add(delta),
            on_chunk,
            on_delta,
        ):
            yield text


def _finalize_stream(
    self,
    state: DeepSeekResponsesStreamState,
    *,
    capture_reasoning: bool,
    effective_schema: Optional[dict],
    response_model: Optional[Any],
    upload_ids: tuple[str, ...] = (),
    pdf_contents: tuple[bytes, ...] = (),
) -> ChatResponse:
    if state.terminal_event in {
        "response.failed",
        "response.incomplete",
        "response.cancelled",
    }:
        if state.terminal_error_handler is not None:
            state.terminal_error_handler(
                terminal_payload=state.terminal_payload,
                detail=state.terminal_detail
                or f"DeepSeek {state.terminal_event} event did not include a response object",
            )
        # Keep parser behavior for package-local parser calls without a
        # request-bound client policy.
        return DeepSeekResponsesStreamParser.finalize(
            state,
            model=self.model,
            capture_reasoning=capture_reasoning,
        )
    chat_response = self._finalize_stream_response(
        DeepSeekResponsesStreamParser.finalize(
            state,
            model=self.model,
            capture_reasoning=capture_reasoning,
        ),
        reasoning_collector=state.reasoning_collector,
        effective_schema=effective_schema,
        response_model=response_model,
    )
    if pdf_contents:
        chat_response.apply_cost_breakdown([], accounting_complete=False)
    store_reasoning_replay(
        chat_response,
        state.final_response or {},
        model=self.model,
        upload_ids=upload_ids,
        pdf_contents=pdf_contents,
    )
    return chat_response


def _record_deepseek_reasoning_event(
    self,
    event: Any,
    state: DeepSeekResponsesStreamState,
    *,
    on_reasoning: Optional[OnReasoning],
) -> None:
    if state.terminal_event is not None:
        return
    if state.reasoning_collector is None or state.reasoning_response is None:
        return
    reasoning = DeepSeekResponsesStreamParser.reasoning_delta(event)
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


async def _record_deepseek_reasoning_event_async(
    self,
    event: Any,
    state: DeepSeekResponsesStreamState,
    *,
    on_reasoning: Optional[AsyncOnReasoning],
) -> None:
    if state.terminal_event is not None:
        return
    if state.reasoning_collector is None or state.reasoning_response is None:
        return
    reasoning = DeepSeekResponsesStreamParser.reasoning_delta(event)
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


class DeepSeekResponsesStreamParser:
    """Parse semantic Responses events without owning transport resources."""

    TERMINAL_EVENTS = {
        "response.completed",
        "response.incomplete",
        "response.failed",
        "response.cancelled",
    }

    @staticmethod
    def new_state(
        *,
        buffer_chars: Optional[int],
        capture_reasoning: bool = False,
    ) -> DeepSeekResponsesStreamState:
        return LLMAdapterBase._create_stream_state(
            buffer_chars, capture_reasoning, state_type=DeepSeekResponsesStreamState
        )

    @classmethod
    def consume_event(
        cls,
        event: SSEEvent,
        state: DeepSeekResponsesStreamState,
        *,
        record_text_delta: bool = True,
    ) -> Optional[str]:
        """Record one event and return one visible text delta, if present."""
        payload = event.data if isinstance(event.data, Mapping) else {}
        event_type = event.event or payload.get("type")
        if not isinstance(event_type, str):
            return None

        # A Responses terminal event closes the stream state.  Ignore any
        # trailing provider frames rather than allowing a later event to turn
        # an incomplete/failed stream into an apparent success.
        if state.terminal_event is not None:
            return None

        response_data = payload.get("response")
        if isinstance(response_data, Mapping):
            state.response_metadata.update(response_data)

        raw_usage = _ResponsesStreamingMixin._response_event_usage(
            payload,
            response_data,
        )
        usage = cls._normalize_usage(raw_usage)
        if usage is not None:
            state.usage = usage
            state.raw_usage = dict(raw_usage)
            state.usage_tracker.record(state.chunk_buffer, usage)

        if event_type in cls.TERMINAL_EVENTS:
            cls._record_terminal(event_type, payload, state)
            return None

        if event_type == "response.output_text.delta":
            delta = payload.get("delta")
            if delta is None:
                return None
            if not isinstance(delta, str):
                raise LLMAPIClientError(
                    detail="DeepSeek Responses output_text delta must be a string",
                )
            if delta:
                if record_text_delta:
                    state.text_parts.append(delta)
                cls._record_output_text(
                    payload,
                    delta,
                    state,
                    authoritative=False,
                )
                return delta
        elif event_type == "response.output_text.done":
            text = payload.get("text")
            if text is None:
                return None
            if not isinstance(text, str):
                raise LLMAPIClientError(
                    detail="DeepSeek Responses output_text done text must be a string",
                )
            current_text = "".join(state.text_parts)
            if not current_text:
                state.text_parts.append(text)
            elif current_text != text:
                state.text_parts[:] = [text]
            cls._record_output_text(
                payload,
                text,
                state,
                authoritative=True,
            )
            if not current_text:
                return text or None
        elif event_type == "response.output_item.added":
            cls._record_output_item(
                payload,
                payload.get("item"),
                state,
                authoritative=False,
            )
        elif event_type == "response.output_item.done":
            cls._record_output_item(
                payload,
                payload.get("item"),
                state,
                authoritative=True,
            )
        elif event_type in {
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        }:
            cls._record_function_arguments(event_type, payload, state)
        elif event_type in {
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
        }:
            cls._record_reasoning_text(event_type, payload, state)
        return None

    @staticmethod
    def reasoning_delta(event: SSEEvent) -> Optional[tuple[str, str]]:
        """Return one visible reasoning fragment and its Core event kind."""
        payload = event.data if isinstance(event.data, Mapping) else {}
        event_type = event.event or payload.get("type")
        if event_type not in {
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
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
    def finalize(
        cls,
        state: DeepSeekResponsesStreamState,
        *,
        model: str,
        capture_reasoning: bool = False,
    ) -> ChatResponse:
        """Build a response only after a successful completed terminal event."""
        if state.terminal_event != "response.completed":
            detail = state.terminal_detail or (
                "DeepSeek Responses stream ended without response.completed"
            )
            raise LLMAPIClientError(detail=detail)

        terminal_response = state.final_response
        if (
            not isinstance(terminal_response, Mapping)
            or terminal_response.get("object") != "response"
        ):
            raise LLMAPIClientError(
                detail=(
                    "DeepSeek Responses completed event must include a response "
                    "object"
                ),
            )
        if not isinstance(terminal_response.get("output"), list):
            raise LLMAPIClientError(
                detail="DeepSeek Responses API response.output must be an array",
            )

        response = cls._materialize_response(
            state,
            terminal_response,
            model=model,
        )
        state.final_response = response
        if response.get("status") not in {None, "completed"}:
            raise LLMAPIClientError(
                detail="DeepSeek Responses completed event has a non-completed status",
            )

        completed_response = dict(response)
        completed_response.setdefault("model", model)
        completed_response.setdefault("status", "completed")
        chat_response = ChatResponse.from_openai_responses_response(
            completed_response,
            capture_reasoning=capture_reasoning,
        )
        if state.usage is not None:
            chat_response.usage = state.usage
        return chat_response

    @classmethod
    def _record_terminal(
        cls,
        event_type: str,
        payload: Mapping[str, Any],
        state: DeepSeekResponsesStreamState,
    ) -> None:
        if state.terminal_event is not None:
            return
        if event_type in {"response.failed", "response.incomplete", "response.cancelled"}:
            state.terminal_payload = dict(payload)
        response_data = payload.get("response")
        if not isinstance(response_data, Mapping):
            state.terminal_event = event_type
            if event_type == "response.failed":
                state.terminal_detail = cls._failed_detail({}, payload.get("error"))
            else:
                state.terminal_detail = (
                    f"DeepSeek {event_type} event did not include a response object"
                )
            return

        state.terminal_event = event_type
        state.final_response = dict(response_data)
        if event_type == "response.incomplete":
            details = response_data.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, Mapping) else None
            suffix = f": {reason}" if isinstance(reason, str) and reason else ""
            state.terminal_detail = (
                "DeepSeek Responses stream ended incomplete; partial output is not "
                f"a completed response{suffix}"
            )
        elif event_type == "response.failed":
            state.terminal_detail = cls._failed_detail(
                response_data,
                payload.get("error"),
            )
        elif event_type == "response.cancelled":
            state.terminal_detail = (
                "DeepSeek Responses stream was cancelled; partial output is not a "
                "completed response"
            )

    @classmethod
    def _record_output_item(
        cls,
        payload: Mapping[str, Any],
        raw_item: Any,
        state: DeepSeekResponsesStreamState,
        *,
        authoritative: bool,
    ) -> None:
        if not isinstance(raw_item, Mapping):
            return
        index = cls._output_index(payload, raw_item, state)
        item = dict(raw_item)
        item_id = item.get("id") or payload.get("item_id")
        if isinstance(item_id, str) and item_id:
            state.output_item_indexes[item_id] = index

        # ``output_item.done`` is authoritative for an item.  Replacing it
        # avoids duplicating reasoning text already received as deltas while
        # still retaining fragments when a provider sends only a partial item.
        if authoritative:
            existing = state.output_items.get(index)
            if existing and item.get("type") == "function_call":
                if not item.get("arguments"):
                    item["arguments"] = existing.get("arguments", "")
            state.output_items[index] = item
        else:
            existing = state.output_items.setdefault(index, {})
            existing.update(item)

    @classmethod
    def _record_function_arguments(
        cls,
        event_type: str,
        payload: Mapping[str, Any],
        state: DeepSeekResponsesStreamState,
    ) -> None:
        raw_delta = payload.get("delta")
        raw_arguments = payload.get("arguments")
        if event_type.endswith(".delta"):
            if raw_delta is None:
                return
            if not isinstance(raw_delta, str):
                raise LLMAPIClientError(
                    detail=(
                        "DeepSeek Responses function_call_arguments delta must be "
                        "a string"
                    ),
                )
            text = raw_delta
        else:
            if raw_arguments is None:
                return
            if not isinstance(raw_arguments, str):
                raise LLMAPIClientError(
                    detail=(
                        "DeepSeek Responses function_call_arguments must be a "
                        "string"
                    ),
                )
            text = raw_arguments

        index = cls._output_index(payload, {}, state)
        item = state.output_items.setdefault(index, {"type": "function_call"})
        item.setdefault("type", "function_call")
        parts = state.function_argument_parts.setdefault(index, [])
        if event_type.endswith(".done"):
            parts[:] = [text]
        else:
            parts.append(text)
        item["arguments"] = "".join(parts)

        item_id = payload.get("item_id")
        if isinstance(item_id, str) and item_id:
            state.output_item_indexes[item_id] = index

    @classmethod
    def _record_output_text(
        cls,
        payload: Mapping[str, Any],
        text: str,
        state: DeepSeekResponsesStreamState,
        *,
        authoritative: bool,
    ) -> None:
        raw_index = payload.get("output_index")
        if not isinstance(raw_index, int) or isinstance(raw_index, bool):
            return
        state.next_output_index = max(state.next_output_index, raw_index + 1)
        item = state.output_items.setdefault(raw_index, {"type": "message"})
        if item.get("type") != "message":
            return
        content = item.setdefault("content", [])
        if not isinstance(content, list):
            content = []
            item["content"] = content
        text_parts = [
            part
            for part in content
            if isinstance(part, dict) and part.get("type") == "output_text"
        ]
        if authoritative and text_parts:
            text_parts[0]["text"] = text
            return
        if text_parts:
            current = text_parts[0].get("text")
            if isinstance(current, str):
                text_parts[0]["text"] = current + text
                return
        content.append({"type": "output_text", "text": text})

    @classmethod
    def _record_reasoning_text(
        cls,
        event_type: str,
        payload: Mapping[str, Any],
        state: DeepSeekResponsesStreamState,
    ) -> None:
        text = payload.get("delta")
        if event_type.endswith(".done"):
            text = payload.get("text", payload.get("delta"))
        if text is None:
            return
        if not isinstance(text, str):
            raise LLMAPIClientError(
                detail="DeepSeek Responses reasoning text must be a string",
            )
        if not text:
            return
        index = cls._output_index(payload, {}, state)
        item = state.output_items.setdefault(index, {"type": "reasoning"})
        item.setdefault("type", "reasoning")
        kind = (
            "summary"
            if "summary" in event_type
            else "content"
        )
        key = "summary" if kind == "summary" else "content"
        part_type = "summary_text" if kind == "summary" else "reasoning_text"
        parts = item.setdefault(key, [])
        if not isinstance(parts, list):
            parts = []
            item[key] = parts
        if event_type.endswith(".done") and parts:
            # A done event contains the authoritative aggregate text.
            parts[:] = [{"type": part_type, "text": text}]
        else:
            parts.append({"type": part_type, "text": text})

    @classmethod
    def _output_index(
        cls,
        payload: Mapping[str, Any],
        item: Mapping[str, Any],
        state: DeepSeekResponsesStreamState,
    ) -> int:
        raw_index = payload.get("output_index")
        if not isinstance(raw_index, int) or isinstance(raw_index, bool):
            raw_index = item.get("output_index")
        if isinstance(raw_index, int) and not isinstance(raw_index, bool):
            state.next_output_index = max(state.next_output_index, raw_index + 1)
            return raw_index
        item_id = payload.get("item_id") or item.get("id")
        if isinstance(item_id, str) and item_id in state.output_item_indexes:
            return state.output_item_indexes[item_id]
        index = state.next_output_index
        state.next_output_index += 1
        return index

    @classmethod
    def _materialize_response(
        cls,
        state: DeepSeekResponsesStreamState,
        terminal_response: Mapping[str, Any],
        *,
        model: str,
    ) -> dict[str, Any]:
        response = dict(terminal_response)
        raw_output = response.get("output")
        output = (
            [dict(item) for item in raw_output if isinstance(item, Mapping)]
            if isinstance(raw_output, list)
            else []
        )

        # Merge incremental items into a terminal response by output index.  A
        # terminal item wins for opaque fields, while accumulated arguments and
        # reasoning text fill gaps in truncated terminal payloads.
        for index in sorted(state.output_items):
            item = state.output_items[index]
            if (
                index < len(output)
                and isinstance(output[index], Mapping)
                and output[index].get("type") == item.get("type")
            ):
                merged = dict(item)
                merged.update(output[index])
                if item.get("type") == "function_call" and not merged.get("arguments"):
                    merged["arguments"] = item.get("arguments", "")
                output[index] = merged
            else:
                output.append(dict(item))

        if state.text_parts and not cls._has_complete_text_item(output):
            output.insert(
                0,
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "".join(state.text_parts)}
                    ],
                },
            )
        response.update(
            {
                "object": response.get("object", "response"),
                "model": response.get("model", model),
                "output": output,
                "status": response.get("status", "completed"),
            }
        )
        if state.usage is not None:
            response["usage"] = state.raw_usage or {
                "input_tokens": state.usage.input_tokens,
                "output_tokens": state.usage.output_tokens,
                "total_tokens": state.usage.total_tokens,
            }
        return response

    @staticmethod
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

    @staticmethod
    def _failed_detail(
        response_data: Mapping[str, Any],
        raw_event_error: Any = None,
    ) -> str:
        error = response_data.get("error")
        if not isinstance(error, Mapping):
            error = raw_event_error
        if isinstance(error, Mapping):
            message = error.get("message") or error.get("code")
            if message:
                return f"DeepSeek Responses stream failed: {message}"
        return "DeepSeek Responses stream failed"

    @staticmethod
    def _normalize_usage(raw_usage: Any) -> Optional[Usage]:
        return normalize_deepseek_usage(raw_usage)


__all__ = [
    "DeepSeekResponsesStreamParser",
    "DeepSeekResponsesStreamState",
]
