"""Pure xAI stream-policy and compatibility-facade checks."""

from __future__ import annotations

from pathlib import Path
import inspect
import sys

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

from llm_api_adapter.adapters.base_adapter import _StreamState
from llm_api_adapter.adapters.openai_compatible.responses.streaming import (
    _ResponsesStreamState,
)
from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.streaming import (
    StreamChunkBuffer,
    StreamReasoningCollector,
    StreamUsageTracker,
)
from llm_api_adapter.llms.transports import SSEEvent
from llm_api_adapter_xai.streaming import (
    XAIResponsesStreamParser,
    XAIResponsesStreamState,
    _attach_native_observation,
    _native_final_response,
    _observe_native_snapshot,
    _record_native_event,
    _reconstruct_native_response,
)


def _shared_state() -> _StreamState:
    return _StreamState(
        chunk_buffer=StreamChunkBuffer(None),
        usage_tracker=StreamUsageTracker(),
        reasoning_collector=None,
        reasoning_response=None,
    )


def _responses_state() -> _ResponsesStreamState:
    return _ResponsesStreamState(
        chunk_buffer=StreamChunkBuffer(None),
        usage_tracker=StreamUsageTracker(),
        reasoning_collector=None,
        reasoning_response=None,
    )


def _item(text: str) -> dict[str, object]:
    return {
        "type": "message",
        "content": [{"type": "output_text", "text": text}],
    }


@pytest.mark.unit
def test_policy_attaches_invocation_local_private_observation_to_shared_state():
    first = _shared_state()
    second = _shared_state()

    assert _attach_native_observation(first) is first
    assert _attach_native_observation(second) is second
    first_observation = first._xai_stream_observation
    second_observation = second._xai_stream_observation
    assert first_observation is not second_observation
    assert "_xai_stream_observation" not in repr(first)
    assert not hasattr(first, "output_items")


@pytest.mark.unit
def test_shared_responses_state_remains_owner_of_metadata_and_terminal_envelope():
    state = _responses_state()
    _attach_native_observation(state)
    state.response_metadata["id"] = "shared-metadata"
    state.response_metadata["status"] = "in_progress"
    assert _native_final_response(state, model="grok-4.7")["id"] == "shared-metadata"

    envelope = {
        "id": "shared-terminal",
        "status": "incomplete",
        "output": [],
    }
    state.final_response = envelope
    assert _native_final_response(state, model="grok-4.7") is envelope


@pytest.mark.unit
def test_legacy_state_constructor_and_public_helpers_remain_callable():
    state = XAIResponsesStreamParser.new_state(buffer_chars=None)

    assert isinstance(state, XAIResponsesStreamState)
    assert list(inspect.signature(XAIResponsesStreamState).parameters) == [
        "chunk_buffer",
        "usage_tracker",
        "reasoning_collector",
        "reasoning_response",
        "final_response",
        "response_metadata",
        "text_parts",
        "output_items",
        "usage",
        "reported_cost_in_usd_ticks",
        "next_output_index",
    ]
    assert callable(XAIResponsesStreamParser._record_output_item)
    assert callable(XAIResponsesStreamParser._build_response)
    assert callable(XAIResponsesStreamParser._has_complete_text_item)


@pytest.mark.unit
def test_native_item_indices_keep_missing_boolean_negative_and_repeat_rules():
    state = XAIResponsesStreamParser.new_state(buffer_chars=None)
    entries = [
        ({"output_index": 4}, "first"),
        ({"output_index": -2}, "negative"),
        ({"output_index": True}, "boolean"),
        ({}, "missing"),
        ({"output_index": 4}, "replacement"),
    ]

    for payload, label in entries:
        event_type = _observe_native_snapshot(
            SSEEvent(event="response.output_item.done", data=payload), state,
        )
        _record_native_event(
            SSEEvent(
                event="response.output_item.done",
                data={**payload, "item": _item(label)},
            ),
            event_type,
            state,
        )

    assert state.next_output_index == 7
    assert state.output_items == {
        -2: _item("negative"),
        4: _item("replacement"),
        5: _item("boolean"),
        6: _item("missing"),
    }
    assert [item["content"][0]["text"] for item in _reconstruct_native_response(
        state, model="grok-4.7",
    )["output"]] == ["negative", "replacement", "boolean", "missing"]


@pytest.mark.unit
def test_native_snapshot_precedence_and_final_usage_are_independent():
    state = XAIResponsesStreamParser.new_state(buffer_chars=None)
    first = SSEEvent(
        event="response.output_text.delta",
        data={
            "type": "response.output_item.done",
            "usage": {"input_tokens": 8, "cost_in_usd_ticks": 0},
            "response": {
                "model": "grok-4.6",
                "usage": {"output_tokens": 90, "cost_in_usd_ticks": 900},
            },
        },
    )
    event_type = _observe_native_snapshot(first, state)
    _record_native_event(first, event_type, state)
    assert state.output_items == {}
    assert state.usage == {"input_tokens": 8, "cost_in_usd_ticks": 0}
    assert state.reported_cost_in_usd_ticks == 0

    later = SSEEvent(
        event="response.output_text.delta",
        data={"usage": {"output_tokens": 3, "cost_in_usd_ticks": True}},
    )
    _observe_native_snapshot(later, state)
    assert state.usage == {"output_tokens": 3, "cost_in_usd_ticks": True}
    assert state.reported_cost_in_usd_ticks == 0
    assert "input_tokens" not in state.usage


@pytest.mark.unit
def test_legacy_state_replacements_and_earlier_usage_snapshots_remain_authoritative():
    state = XAIResponsesStreamParser.new_state(buffer_chars=None)
    XAIResponsesStreamParser.consume_event(
        SSEEvent(
            event="response.output_text.delta",
            data={"delta": "first"},
        ),
        state,
    )
    XAIResponsesStreamParser.consume_event(
        SSEEvent(
            event="response.output_text.delta",
            data={"delta": "second", "usage": {"input_tokens": 3, "output_tokens": 1}},
        ),
        state,
    )
    first_usage = state.usage
    XAIResponsesStreamParser.consume_event(
        SSEEvent(
            event="response.output_text.delta",
            data={"delta": "third", "usage": {"output_tokens": 2}},
        ),
        state,
    )

    assert first_usage == {"input_tokens": 3, "output_tokens": 1}
    assert state.usage == {"output_tokens": 2}

    replacement = {7: _item("replacement")}
    state.output_items = replacement
    state.next_output_index = 8
    assert XAIResponsesStreamParser._build_response(
        state, model="grok-4.7",
    )["output"] == [_item("replacement")]
    XAIResponsesStreamParser._record_output_item(
        {}, _item("after replacement"), state,
    )
    assert state.next_output_index == 9
    assert state.output_items[8] == _item("after replacement")


@pytest.mark.unit
def test_malformed_usage_keeps_snapshot_but_prevents_later_event_mutation():
    state = XAIResponsesStreamParser.new_state(buffer_chars=None)
    event = SSEEvent(
        event="response.output_item.done",
        data={
            "output_index": 3,
            "item": _item("not recorded"),
            "usage": {
                "input_tokens": 4,
                "cost_in_usd_ticks": 12,
                "input_tokens_details": {"cached_tokens": True},
            },
            "response": {"id": "metadata-snapshot"},
        },
    )

    with pytest.raises(LLMAPIClientError):
        XAIResponsesStreamParser.consume_event(event, state)

    assert state.response_metadata == {"id": "metadata-snapshot"}
    assert state.usage == event.data["usage"]
    assert state.reported_cost_in_usd_ticks == 12
    assert state.output_items == {}
    assert state.next_output_index == 0
    assert state.final_response is None


@pytest.mark.unit
def test_reconstruction_prefers_terminal_envelope_and_deduplicates_complete_text():
    state = XAIResponsesStreamParser.new_state(buffer_chars=None)
    XAIResponsesStreamParser.consume_event(
        SSEEvent(
            event="response.output_text.delta",
            data={"delta": "fragmented"},
        ),
        state,
    )
    XAIResponsesStreamParser.consume_event(
        SSEEvent(
            event="response.output_item.done",
            data={"item": _item("complete"), "output_index": 0},
        ),
        state,
    )
    reconstructed = _reconstruct_native_response(
        state, model="grok-4.7", text_parts=state.text_parts,
    )
    assert [part["text"] for item in reconstructed["output"] for part in item["content"]] == [
        "complete",
    ]

    envelope = {
        "id": "final-id",
        "status": "incomplete",
        "output": [_item("authoritative")],
    }
    final_event = SSEEvent(
        event="response.incomplete",
        data={"response": envelope},
    )
    event_type = _observe_native_snapshot(final_event, state)
    _record_native_event(final_event, event_type, state)
    assert _native_final_response(state, model="grok-4.7") == envelope

    assert XAIResponsesStreamParser.finalize(
        state, model="grok-4.7",
    ).finish_reason == "incomplete"
