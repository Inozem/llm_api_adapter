"""Invocation-local Kimi reasoning observation and source ownership."""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from llm_api_adapter.adapters.base_adapter import (
    AsyncOnReasoning,
    LLMAdapterBase,
    OnReasoning,
)
from llm_api_adapter.adapters.streaming import StreamReasoningCollector
from llm_api_adapter.llms.transports import SSEEvent
from llm_api_adapter.models.responses.chat_response import ChatResponse


@dataclass
class _KimiStreamInvocation:
    """Request-local reasoning policy carried by a shallow adapter view."""

    capture_reasoning: bool
    collector: StreamReasoningCollector | None
    response: ChatResponse | None
    on_reasoning: OnReasoning | None = None
    on_async_reasoning: AsyncOnReasoning | None = None
    provider_events: Iterator[SSEEvent] | None = None
    async_provider_events: AsyncIterator[SSEEvent] | None = None
    async_consumer: AsyncIterator[str] | None = None


def new_stream_invocation(
    *,
    capture_reasoning: bool,
    on_reasoning: OnReasoning | None = None,
    on_async_reasoning: AsyncOnReasoning | None = None,
) -> _KimiStreamInvocation:
    """Create the request-local state used by the native stream hooks."""
    return _KimiStreamInvocation(
        capture_reasoning=capture_reasoning,
        collector=LLMAdapterBase._create_reasoning_collector()
        if capture_reasoning
        else None,
        response=ChatResponse() if capture_reasoning else None,
        on_reasoning=on_reasoning,
        on_async_reasoning=on_async_reasoning,
    )


def create_stream_view(adapter: Any, invocation: _KimiStreamInvocation) -> Any:
    """Bind invocation state to an isolated adapter view for one iterator."""
    view = copy.copy(adapter)
    view._kimi_stream_invocation = invocation
    return view


def normalize_stream_choice(choice: Any) -> Any:
    """Apply Kimi's tolerant choice policy before Compatible consumes it."""
    if not isinstance(choice, Mapping):
        return choice
    native_choice = dict(choice)
    finish_reason = native_choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        native_choice["finish_reason"] = None
    delta = native_choice.get("delta")
    if isinstance(delta, Mapping) and "refusal" in delta:
        native_delta = dict(delta)
        native_delta.pop("refusal", None)
        native_choice["delta"] = native_delta
    return native_choice


def merge_stream_usage(raw_usage: object, legacy_response: dict[str, Any]) -> None:
    """Merge terminal Kimi usage into metadata already observed for this stream."""
    if not isinstance(raw_usage, Mapping):
        return
    existing = legacy_response.get("usage")
    merged = dict(existing) if isinstance(existing, Mapping) else {}
    merged.update(raw_usage)
    if merged:
        legacy_response["usage"] = merged


def normalize_tool_call_fragments(raw_tool_calls: list[Any]) -> list[dict[str, Any]]:
    """Keep only indexed Kimi fragments and copy mapping arguments before assembly."""
    normalized_calls: list[dict[str, Any]] = []
    for raw_call in raw_tool_calls:
        if not isinstance(raw_call, Mapping):
            continue
        index = raw_call.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        call = dict(raw_call)
        function = call.get("function")
        if isinstance(function, Mapping):
            normalized_function = dict(function)
            arguments = normalized_function.get("arguments")
            if isinstance(arguments, Mapping):
                normalized_function["arguments"] = dict(arguments)
            call["function"] = normalized_function
        normalized_calls.append(call)
    return normalized_calls


def apply_stream_envelope_defaults(
    legacy_response: dict[str, Any],
    model: str,
) -> None:
    """Apply Kimi's model fallback and omit empty stream usage before parsing."""
    if not legacy_response.get("model"):
        legacy_response["model"] = model
    if not legacy_response.get("usage"):
        legacy_response.pop("usage", None)


def observe_sync_events(
    adapter: LLMAdapterBase,
    inherited: Iterator[SSEEvent],
    invocation: _KimiStreamInvocation,
) -> Iterator[SSEEvent]:
    """Observe reasoning outside provider translation and own only its wrapper."""
    try:
        for event in inherited:
            _record_sync_reasoning(adapter, event, invocation)
            yield event
    except BaseException:
        close_sync_layers(inherited, suppress_errors=True)
        raise
    else:
        close_sync_layers(inherited, suppress_errors=False)


async def observe_async_events(
    adapter: LLMAdapterBase,
    inherited: AsyncIterator[SSEEvent],
    invocation: _KimiStreamInvocation,
) -> AsyncIterator[SSEEvent]:
    """Async observer; the inherited async execution owns raw provider events."""
    async with adapter._closing_async_source(inherited):
        async for event in inherited:
            await _record_async_reasoning(adapter, event, invocation)
            yield event


def close_sync_consumer(
    source: Iterator[SSEEvent],
    consumer: Iterator[str],
    invocation: _KimiStreamInvocation | None,
) -> Iterator[str]:
    """Delegate assembly to Core and close every owned sync layer."""
    try:
        yield from consumer
    except BaseException:
        close_sync_layers(
            consumer,
            invocation.provider_events if invocation is not None else None,
            source,
            suppress_errors=True,
        )
        raise
    else:
        close_sync_layers(
            consumer,
            invocation.provider_events if invocation is not None else None,
            source,
            suppress_errors=False,
        )


def close_sync_layers(
    *sources: Iterator[Any] | None,
    suppress_errors: bool,
) -> None:
    first_error: BaseException | None = None
    for source in sources:
        if source is None:
            continue
        close = getattr(source, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except BaseException as error:
            if first_error is None:
                first_error = error
    if first_error is not None and not suppress_errors:
        raise first_error


async def close_async_layers(
    adapter: LLMAdapterBase,
    *sources: AsyncIterator[Any] | None,
    suppress_errors: bool,
) -> None:
    first_error: BaseException | None = None
    for source in sources:
        if source is None:
            continue
        try:
            async with adapter._closing_async_source(source):
                pass
        except BaseException as error:
            if first_error is None:
                first_error = error
    if first_error is not None and not suppress_errors:
        raise first_error


def _record_sync_reasoning(
    adapter: LLMAdapterBase,
    event: SSEEvent,
    invocation: _KimiStreamInvocation,
) -> None:
    if not invocation.capture_reasoning or invocation.collector is None or invocation.response is None:
        return
    for text in _reasoning_texts(event):
        adapter._record_reasoning_event(
            invocation.response,
            invocation.collector,
            text,
            capture_reasoning=True,
            on_reasoning=invocation.on_reasoning,
        )


async def _record_async_reasoning(
    adapter: LLMAdapterBase,
    event: SSEEvent,
    invocation: _KimiStreamInvocation,
) -> None:
    if not invocation.capture_reasoning or invocation.collector is None or invocation.response is None:
        return
    for text in _reasoning_texts(event):
        await adapter._record_async_reasoning_event(
            invocation.response,
            invocation.collector,
            text,
            capture_reasoning=True,
            on_reasoning=invocation.on_async_reasoning,
        )


def _reasoning_texts(event: SSEEvent) -> tuple[str, ...]:
    payload = event.data
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    if not isinstance(choices, list):
        return ()
    texts: list[str] = []
    for choice in choices:
        if not isinstance(choice, Mapping) or choice.get("index", 0) != 0:
            continue
        delta = choice.get("delta")
        text = delta.get("reasoning_content") if isinstance(delta, Mapping) else None
        if isinstance(text, str) and text:
            texts.append(text)
    return tuple(texts)


__all__ = [
    "_KimiStreamInvocation",
    "apply_stream_envelope_defaults",
    "close_async_layers",
    "close_sync_consumer",
    "create_stream_view",
    "merge_stream_usage",
    "new_stream_invocation",
    "normalize_stream_choice",
    "normalize_tool_call_fragments",
    "observe_async_events",
    "observe_sync_events",
]
