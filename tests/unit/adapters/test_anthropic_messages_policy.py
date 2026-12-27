"""Characterize native policy while proving shared Messages execution ownership."""

from unittest.mock import AsyncMock, patch

import pytest

from src.llm_api_adapter.adapters.anthropic.adapter import AnthropicAdapter
from src.llm_api_adapter.adapters.anthropic_compatible import payloads as shared_payloads
from src.llm_api_adapter.adapters.anthropic_compatible import streaming as shared_streaming
from src.llm_api_adapter.llms.anthropic.async_client import ClaudeAsyncClient
from src.llm_api_adapter.llms.anthropic.sync_client import ClaudeSyncClient
from src.llm_api_adapter.llms.streaming import SSEEvent
from src.llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from src.llm_api_adapter.models.messages.chat_message import UserMessage
from tests.fixtures.structured_output import FLAT_OBJECT_SCHEMA
from tests.fixtures.anthropic_compatible import messages_event_trace
from pydantic import BaseModel, ConfigDict


class _AnswerModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


def _adapter():
    return AnthropicAdapter(api_key="test-key", model="claude-sonnet-4-6")


@pytest.mark.unit
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
@pytest.mark.parametrize("structured", ["json_schema", "response_model"])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream_chat", "astream_chat"])
def test_native_56_parses_last_text_block_only_on_end_turn(model, structured, mode):
    adapter = AnthropicAdapter(api_key="test-key", model=model)
    raw = {"model": model, "stop_reason": "end_turn", "content": [
        {"type": "text", "text": "not json"},
        {"type": "text", "text": '{"answer":"ok"}'},
        {"type": "tool_use", "id": "safe", "name": "tool", "input": {}},
    ]}
    kwargs = {"json_schema": FLAT_OBJECT_SCHEMA} if structured == "json_schema" else {
        "response_model": _AnswerModel
    }
    if mode == "chat":
        with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
            result = adapter.chat([UserMessage("hello")], max_tokens=64, **kwargs)
    elif mode == "achat":
        async def run_chat():
            with patch.object(ClaudeAsyncClient, "chat_completion", new_callable=AsyncMock, return_value=raw):
                return await adapter.achat([UserMessage("hello")], max_tokens=64, **kwargs)
        import asyncio
        result = asyncio.run(run_chat())
    else:
        events = [
            SSEEvent(event="message_start", data={"message": {"id": "msg-1", "model": model, "role": "assistant", "content": [], "usage": {"input_tokens": 3}}}),
            SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "text", "text": ""}}),
            SSEEvent(event="content_block_delta", data={"index": 0, "delta": {"type": "text_delta", "text": "not json"}}),
            SSEEvent(event="content_block_stop", data={"index": 0}),
            SSEEvent(event="content_block_start", data={"index": 1, "content_block": {"type": "text", "text": ""}}),
            SSEEvent(event="content_block_delta", data={"index": 1, "delta": {"type": "text_delta", "text": '{"answer":"ok"}'}}),
            SSEEvent(event="content_block_stop", data={"index": 1}),
            SSEEvent(event="message_delta", data={"delta": {"stop_reason": "end_turn"}}),
            SSEEvent(event="message_stop", data={}),
        ]
        done = []
        if mode == "stream_chat":
            with patch.object(ClaudeSyncClient, "stream", return_value=iter(events)):
                list(adapter.stream_chat([UserMessage("hello")], max_tokens=64, on_done=done.append, **kwargs))
        else:
            async def run_stream():
                async def event_source():
                    for event in events:
                        yield event
                async def on_done(response):
                    done.append(response)
                with patch.object(ClaudeAsyncClient, "stream", return_value=event_source()):
                    async for _ in adapter.astream_chat([UserMessage("hello")], max_tokens=64, on_done=on_done, **kwargs):
                        pass
            import asyncio
            asyncio.run(run_stream())
        result = done[0]
    assert result.content == '{"answer":"ok"}'
    assert result.parsed_json == {"answer": "ok"}
    if structured == "response_model":
        assert isinstance(result.parsed_model, _AnswerModel)
        assert result.parsed_model.answer == "ok"


@pytest.mark.unit
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_native_56_schema_failure_preserves_reason_and_suppresses_tool_calls(model):
    adapter = AnthropicAdapter(api_key="test-key", model=model)
    raw = {"model": model, "stop_reason": "schema_enforcement_failed", "content": [
        {"type": "text", "text": '{"answer":"looks valid"}'},
        {"type": "tool_use", "id": "partial", "name": "tool", "input": "unfinished"},
    ]}
    with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
        result = adapter.chat(
            [UserMessage("hello")], max_tokens=64, json_schema=FLAT_OBJECT_SCHEMA
        )
    assert result.finish_reason == "schema_enforcement_failed"
    assert result.incomplete_reason == "schema_enforcement_failed"
    assert result.parsed_json is None
    assert not result.tool_calls


@pytest.mark.unit
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_native_56_stream_schema_failure_suppresses_unfinished_tool_and_callbacks(model):
    adapter = AnthropicAdapter(api_key="test-key", model=model)
    events = messages_event_trace(
        blocks=[
            {"type": "text", "text": '{"answer":"looks valid"}'},
            {"type": "tool_use", "id": "partial", "name": "tool", "input": {}},
        ],
        stop_reason="schema_enforcement_failed",
        close_last_block=False,
        model=model,
    )
    done = []
    calls = []
    with patch.object(ClaudeSyncClient, "stream", return_value=iter(events)):
        list(adapter.stream_chat(
            [UserMessage("hello")], max_tokens=64, json_schema=FLAT_OBJECT_SCHEMA,
            on_done=done.append, on_tool_call=calls.append,
        ))
    response = done[0]
    assert response.finish_reason == "schema_enforcement_failed"
    assert response.incomplete_reason == "schema_enforcement_failed"
    assert response.parsed_json is None and response.parsed_model is None
    assert not response.tool_calls and not calls


@pytest.mark.unit
def test_native_56_non_end_turn_does_not_parse_valid_json():
    adapter = AnthropicAdapter(api_key="test-key", model="claude-opus-5-6")
    raw = {"model": adapter.model, "stop_reason": "stop_sequence", "content": [
        {"type": "text", "text": '{"answer":"valid"}'},
    ]}
    with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
        result = adapter.chat([UserMessage("hello")], max_tokens=64, json_schema=FLAT_OBJECT_SCHEMA)
    assert result.finish_reason == "stop_sequence"
    assert result.parsed_json is None


@pytest.mark.unit
@pytest.mark.parametrize("include_content", [True, False])
def test_native_56_schema_failure_preserves_terminal_with_null_content(include_content):
    adapter = AnthropicAdapter(api_key="test-key", model="claude-sonnet-5-6")
    raw = {"model": adapter.model, "stop_reason": "schema_enforcement_failed"}
    if include_content:
        raw["content"] = None
    with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
        result = adapter.chat([UserMessage("hello")], max_tokens=64, json_schema=FLAT_OBJECT_SCHEMA)
    assert result.finish_reason == "schema_enforcement_failed"
    assert result.incomplete_reason == "schema_enforcement_failed"
    assert result.parsed_json is None


@pytest.mark.unit
@pytest.mark.parametrize("tail", [None, ""])
def test_native_56_plain_text_join_survives_missing_or_empty_last_text(tail):
    adapter = AnthropicAdapter(api_key="test-key", model="claude-sonnet-5-6")
    raw = {"model": adapter.model, "stop_reason": "end_turn", "content": [
        {"type": "text", "text": "visible"}, {"type": "text", "text": tail},
    ]}
    with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
        result = adapter.chat([UserMessage("hello")], max_tokens=64)
    assert result.content == "visible"


@pytest.mark.unit
def test_native_56_plain_text_without_text_blocks_remains_none():
    adapter = AnthropicAdapter(api_key="test-key", model="claude-opus-5-6")
    raw = {"model": adapter.model, "stop_reason": "end_turn", "content": [
        {"type": "tool_use", "id": "tool", "name": "lookup", "input": {}},
    ]}
    with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
        result = adapter.chat([UserMessage("hello")], max_tokens=64)
    assert result.content is None


@pytest.mark.unit
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-4-6"])
def test_plain_null_only_text_block_remains_none(model):
    adapter = AnthropicAdapter(api_key="test-key", model=model)
    raw = {"model": adapter.model, "stop_reason": "end_turn", "content": [
        {"type": "text", "text": None},
    ]}
    with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
        result = adapter.chat([UserMessage("hello")], max_tokens=64)
    assert result.content is None


@pytest.mark.unit
def test_existing_claude_structured_output_keeps_first_text_behavior():
    adapter = _adapter()
    raw = {"model": adapter.model, "stop_reason": "end_turn", "content": [
        {"type": "text", "text": '{"answer":"first"}'},
        {"type": "text", "text": "invalid second block"},
    ]}
    with patch.object(ClaudeSyncClient, "chat_completion", return_value=raw):
        result = adapter.chat([UserMessage("hello")], max_tokens=64, json_schema=FLAT_OBJECT_SCHEMA)
    assert result.parsed_json == {"answer": "first"}


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["chat", "achat", "stream_chat", "astream_chat"])
def test_native_modes_dispatch_payload_through_shared_assembler(mode):
    adapter = _adapter()
    common = shared_payloads.build_messages_payload
    with patch.object(shared_payloads, "build_messages_payload", wraps=common) as assemble:
        if mode == "chat":
            with patch.object(ClaudeSyncClient, "chat_completion", return_value={"content": []}):
                adapter.chat([UserMessage("hello")], max_tokens=16)
        elif mode == "achat":
            with patch.object(ClaudeAsyncClient, "chat_completion", new_callable=AsyncMock, return_value={"content": []}):
                import asyncio
                asyncio.run(adapter.achat([UserMessage("hello")], max_tokens=16))
        elif mode == "stream_chat":
            with patch.object(ClaudeSyncClient, "stream", return_value=iter([])):
                list(adapter.stream_chat([UserMessage("hello")], max_tokens=16))
        else:
            async def run():
                async def events():
                    if False:
                        yield None
                with patch.object(ClaudeAsyncClient, "stream", return_value=events()):
                    return [item async for item in adapter.astream_chat([UserMessage("hello")], max_tokens=16)]
            import asyncio
            asyncio.run(run())
    assert assemble.call_count == 1


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["stream_chat", "astream_chat"])
def test_native_stream_modes_dispatch_shared_reconstruction_and_finalize(mode):
    adapter = _adapter()
    raw_events = [
        SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "text", "text": ""}}),
        SSEEvent(event="content_block_delta", data={"index": 0, "delta": {"type": "text_delta", "text": "native"}}),
    ]
    consume, finalize = shared_streaming.consume_messages_event, shared_streaming.finalize_messages_stream
    with patch.object(shared_streaming, "consume_messages_event", wraps=consume) as consume_spy, \
         patch.object(shared_streaming, "finalize_messages_stream", wraps=finalize) as finalize_spy:
        done = []
        if mode == "stream_chat":
            with patch.object(ClaudeSyncClient, "stream", return_value=iter(raw_events)):
                assert list(adapter.stream_chat([UserMessage("hello")], max_tokens=16, on_done=done.append)) == ["native"]
        else:
            async def run():
                async def events():
                    for item in raw_events:
                        yield item
                async_done = []
                async def on_done(response):
                    async_done.append(response)
                with patch.object(ClaudeAsyncClient, "stream", return_value=events()):
                    output = [item async for item in adapter.astream_chat([UserMessage("hello")], max_tokens=16, on_done=on_done)]
                return output, async_done
            import asyncio
            output, done = asyncio.run(run())
            assert output == ["native"]
    assert consume_spy.call_count == 2
    finalize_spy.assert_called_once()
    assert done[0].content == "native"


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["stream_chat", "astream_chat"])
def test_native_partial_usage_snapshot_keeps_zero_fallback_out_of_final_response(mode):
    adapter = _adapter()
    raw_events = [
        SSEEvent(event="message_start", data={"message": {
            "type": "message", "role": "assistant", "id": "msg-1",
            "model": adapter.model, "content": [], "usage": {"input_tokens": 5},
        }}),
        SSEEvent(event="content_block_start", data={
            "index": 0, "content_block": {"type": "text", "text": ""},
        }),
        SSEEvent(event="content_block_delta", data={
            "index": 0, "delta": {"type": "text_delta", "text": "native"},
        }),
    ]
    chunks, done = [], []
    if mode == "stream_chat":
        with patch.object(ClaudeSyncClient, "stream", return_value=iter(raw_events)):
            assert "".join(adapter.stream_chat(
                [UserMessage("hello")], max_tokens=16, buffer_chars=1,
                on_chunk=chunks.append, on_done=done.append,
            )) == "native"
    else:
        async def run():
            async def events():
                for event in raw_events:
                    yield event
            async_chunks, async_done = [], []
            async def on_chunk(chunk):
                async_chunks.append(chunk)
            async def on_done(response):
                async_done.append(response)
            with patch.object(ClaudeAsyncClient, "stream", return_value=events()):
                output = [chunk async for chunk in adapter.astream_chat(
                    [UserMessage("hello")], max_tokens=16, buffer_chars=1,
                    on_chunk=on_chunk, on_done=on_done,
                )]
            return output, async_chunks, async_done
        import asyncio
        output, chunks, done = asyncio.run(run())
        assert "".join(output) == "native"

    assert chunks[0].usage is not None
    assert (
        chunks[0].usage.input_tokens,
        chunks[0].usage.output_tokens,
        chunks[0].usage.total_tokens,
    ) == (5, 0, 5)
    assert len(done) == 1
    assert done[0].usage is not None
    assert (
        done[0].usage.input_tokens,
        done[0].usage.output_tokens,
        done[0].usage.total_tokens,
    ) == (5, None, None)


@pytest.mark.unit
def test_native_duplicate_block_start_replaces_through_shared_consumer():
    adapter = _adapter()
    events = iter([
        SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "text", "text": "old"}}),
        SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "text", "text": "new"}}),
    ])
    with patch.object(ClaudeSyncClient, "stream", return_value=events):
        done = []
        assert list(adapter.stream_chat([UserMessage("hello")], max_tokens=16, on_done=done.append)) == []
    assert done[0].content == "new"


@pytest.mark.unit
def test_shared_consumer_keeps_duplicate_start_strict_by_default():
    state = shared_streaming.MessagesBlockState()
    event = SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "text", "text": ""}})
    shared_streaming.consume_messages_event(state, event)
    with pytest.raises(LLMAPIClientError, match="started more than once"):
        shared_streaming.consume_messages_event(state, event)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["stream_chat", "astream_chat"])
@pytest.mark.parametrize("capture_reasoning", [False, True])
@pytest.mark.parametrize("case", ["bool_index", "text_on_tool", "thinking_on_text", "text_on_unknown"])
def test_native_stream_preserves_historical_delta_tolerance(mode, capture_reasoning, case):
    adapter = _adapter()
    index = True if case == "bool_index" else 0
    block = {
        "bool_index": {"type": "text", "text": ""},
        "text_on_tool": {"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {}},
        "thinking_on_text": {"type": "text", "text": ""},
        "text_on_unknown": {"type": "custom", "value": "kept"},
    }[case]
    delta = (
        {"type": "thinking_delta", "thinking": "private"}
        if case == "thinking_on_text"
        else {"type": "text_delta", "text": "visible"}
    )
    raw_events = [
        SSEEvent(event="content_block_start", data={"index": index, "content_block": block}),
        SSEEvent(event="content_block_delta", data={"index": index, "delta": delta}),
    ]
    reasoning = []
    done = []
    if mode == "stream_chat":
        with patch.object(ClaudeSyncClient, "stream", return_value=iter(raw_events)):
            output = list(adapter.stream_chat(
                [UserMessage("hello")], max_tokens=16, capture_reasoning=capture_reasoning,
            on_reasoning=lambda event: reasoning.append(event.text), on_done=done.append,
            ))
    else:
        async def run():
            async def events():
                for item in raw_events:
                    yield item
            async_reasoning, async_done = [], []
            async def on_reasoning(event):
                async_reasoning.append(event.text)
            async def on_done(response):
                async_done.append(response)
            with patch.object(ClaudeAsyncClient, "stream", return_value=events()):
                output = [item async for item in adapter.astream_chat(
                    [UserMessage("hello")], max_tokens=16, capture_reasoning=capture_reasoning,
                    on_reasoning=on_reasoning, on_done=on_done,
                )]
            return output, async_reasoning, async_done
        import asyncio
        output, reasoning, done = asyncio.run(run())
    expected_visible = "visible" if case != "thinking_on_text" else ""
    assert "".join(output) == expected_visible
    assert reasoning == (["private"] if capture_reasoning and case == "thinking_on_text" else [])
    assert len(done) == 1


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["stream_chat", "astream_chat"])
def test_native_duplicate_tool_start_retains_prior_json_fragments(mode):
    adapter = _adapter()
    events_list = [
        SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {}}}),
        SSEEvent(event="content_block_delta", data={"index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"n":'}}),
        SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {}}}),
        SSEEvent(event="content_block_delta", data={"index": 0, "delta": {"type": "input_json_delta", "partial_json": "2}"}}),
        SSEEvent(event="content_block_stop", data={"index": 0}),
    ]
    if mode == "stream_chat":
        with patch.object(ClaudeSyncClient, "stream", return_value=iter(events_list)):
            done = []
            list(adapter.stream_chat([UserMessage("hello")], max_tokens=16, on_done=done.append))
    else:
        async def run():
            async def events():
                for item in events_list:
                    yield item
            async_done = []
            async def on_done(response):
                async_done.append(response)
            with patch.object(ClaudeAsyncClient, "stream", return_value=events()):
                [item async for item in adapter.astream_chat([UserMessage("hello")], max_tokens=16, on_done=on_done)]
            return async_done
        import asyncio
        done = asyncio.run(run())
    assert done[0].tool_calls[0].arguments == {"n": 2}


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["stream_chat", "astream_chat"])
def test_native_empty_tool_json_fragment_is_ignored(mode):
    adapter = _adapter()
    events_list = [
        SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {}}}),
        SSEEvent(event="content_block_delta", data={"index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}}),
        SSEEvent(event="content_block_stop", data={"index": 0}),
    ]
    if mode == "stream_chat":
        with patch.object(ClaudeSyncClient, "stream", return_value=iter(events_list)):
            done = []
            list(adapter.stream_chat([UserMessage("hello")], max_tokens=16, on_done=done.append))
    else:
        async def run():
            async def events():
                for item in events_list:
                    yield item
            async_done = []
            async def on_done(response):
                async_done.append(response)
            with patch.object(ClaudeAsyncClient, "stream", return_value=events()):
                [item async for item in adapter.astream_chat([UserMessage("hello")], max_tokens=16, on_done=on_done)]
            return async_done
        import asyncio
        done = asyncio.run(run())
    assert done[0].tool_calls[0].arguments == {}


@pytest.mark.unit
def test_shared_consumer_rejects_provider_specific_delta_without_policy():
    state = shared_streaming.MessagesBlockState()
    shared_streaming.consume_messages_event(state, SSEEvent(
        event="content_block_start",
        data={"index": 0, "content_block": {"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {}}},
    ))
    with pytest.raises(LLMAPIClientError, match="does not match its block"):
        shared_streaming.consume_messages_event(state, SSEEvent(
            event="content_block_delta", data={"index": 0, "delta": {"type": "text_delta", "text": "visible"}},
        ))


@pytest.mark.unit
def test_shared_consumer_keeps_boolean_indexes_strict_by_default():
    with pytest.raises(LLMAPIClientError, match="index is invalid"):
        shared_streaming.consume_messages_event(shared_streaming.MessagesBlockState(), SSEEvent(
            event="content_block_start",
            data={"index": True, "content_block": {"type": "text", "text": ""}},
        ))


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["stream_chat", "astream_chat"])
@pytest.mark.parametrize("malformed_type", [[], {}])
def test_native_stream_ignores_unhashable_delta_types(mode, malformed_type):
    adapter = _adapter()
    events_list = [
        SSEEvent(event="content_block_start", data={"index": 0, "content_block": {"type": "text", "text": ""}}),
        SSEEvent(event="content_block_delta", data={"index": 0, "delta": {"type": malformed_type}}),
    ]
    if mode == "stream_chat":
        with patch.object(ClaudeSyncClient, "stream", return_value=iter(events_list)):
            assert list(adapter.stream_chat([UserMessage("hello")], max_tokens=16)) == []
    else:
        async def run():
            async def events():
                for item in events_list:
                    yield item
            with patch.object(ClaudeAsyncClient, "stream", return_value=events()):
                return [item async for item in adapter.astream_chat([UserMessage("hello")], max_tokens=16)]
        import asyncio
        assert asyncio.run(run()) == []


@pytest.mark.unit
def test_shared_consumer_rejects_unhashable_delta_types_cleanly():
    state = shared_streaming.MessagesBlockState()
    shared_streaming.consume_messages_event(state, SSEEvent(
        event="content_block_start",
        data={"index": 0, "content_block": {"type": "text", "text": ""}},
    ))
    with pytest.raises(LLMAPIClientError, match="delta is malformed"):
        shared_streaming.consume_messages_event(state, SSEEvent(
            event="content_block_delta", data={"index": 0, "delta": {"type": []}},
        ))
