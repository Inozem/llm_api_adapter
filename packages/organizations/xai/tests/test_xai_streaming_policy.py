"""Active xAI Responses observation policy checks."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

from llm_api_adapter.adapters.base_adapter import LLMAdapterBase
from llm_api_adapter.adapters.openai_compatible.responses.streaming import (
    _ResponsesStreamState,
    _ResponsesStreamingMixin,
)
from llm_api_adapter.llms.transports import SSEEvent
from llm_api_adapter_xai.streaming import (
    _native_final_response,
    _observation,
    _observe_native_snapshot,
    _record_native_event,
    _reconstruct_native_response,
)


def _state() -> _ResponsesStreamState:
    return LLMAdapterBase._create_stream_state(
        None, state_type=_ResponsesStreamState,
    )


def _item(text: str) -> dict[str, object]:
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


def _observe(event: SSEEvent, state: _ResponsesStreamState):
    return _observe_native_snapshot(
        event,
        state,
        event_usage=_ResponsesStreamingMixin._response_event_usage,
    )


@pytest.mark.unit
def test_observation_is_invocation_local_and_shared_state_owns_terminal_metadata():
    first, second = _state(), _state()
    first_observation = _observation(first)
    second_observation = _observation(second)
    assert first_observation is not second_observation
    assert "_xai_stream_observation" not in repr(first)

    first.response_metadata.update(id="shared-metadata", status="in_progress")
    assert _native_final_response(first, model="grok-4.7")["id"] == "shared-metadata"
    envelope = {"id": "terminal", "status": "incomplete", "output": []}
    first.final_response = envelope
    assert _native_final_response(first, model="grok-4.7") is envelope


@pytest.mark.unit
def test_native_item_indices_and_reconstruction_order():
    state = _state()
    for payload, label in [
        ({"output_index": 4, "type": "response.output_text.delta"}, "first"),
        ({"output_index": -2}, "negative"),
        ({"output_index": True}, "boolean"),
        ({}, "missing"),
        ({"output_index": 4}, "replacement"),
    ]:
        event = SSEEvent(
            event="response.output_item.done",
            data={**payload, "item": _item(label)},
        )
        event_type = _observe(event, state)
        _record_native_event(event, event_type, state)
    observation = _observation(state)
    assert observation.next_output_index == 7
    assert observation.output_items == {
        -2: _item("negative"), 4: _item("replacement"),
        5: _item("boolean"), 6: _item("missing"),
    }
    assert [item["content"][0]["text"] for item in _reconstruct_native_response(
        state, model="grok-4.7",
    )["output"]] == ["negative", "replacement", "boolean", "missing"]


@pytest.mark.unit
def test_usage_snapshots_are_independent_and_terminal_envelope_wins():
    state = _state()
    first = SSEEvent(
        event="response.output_text.delta",
        data={
            "usage": {"input_tokens": 8, "cost_in_usd_ticks": 0},
            "response": {"model": "grok-4.6", "usage": {"output_tokens": 90}},
        },
    )
    event_type = _observe(first, state)
    _record_native_event(first, event_type, state)
    observation = _observation(state)
    assert observation.output_items == {}
    assert observation.usage == {"input_tokens": 8, "cost_in_usd_ticks": 0}
    assert observation.reported_cost_in_usd_ticks == 0
    previous_usage_snapshot = observation.usage

    later = SSEEvent(
        event="response.output_text.delta",
        data={"usage": {"output_tokens": 3, "cost_in_usd_ticks": True}},
    )
    _observe(later, state)
    assert observation.usage == {"output_tokens": 3, "cost_in_usd_ticks": True}
    assert previous_usage_snapshot == {"input_tokens": 8, "cost_in_usd_ticks": 0}
    assert observation.reported_cost_in_usd_ticks == 0

    envelope = {"id": "final", "status": "incomplete", "output": [_item("whole")]}
    terminal = SSEEvent(event="response.incomplete", data={"response": envelope})
    _record_native_event(terminal, _observe(terminal, state), state)
    assert _native_final_response(state, model="grok-4.7") == envelope


@pytest.mark.unit
def test_reconstruction_deduplicates_text_when_complete_item_was_observed():
    state = _state()
    state.text_parts.append("fragmented")
    event = SSEEvent(
        event="response.output_item.done",
        data={"item": _item("complete"), "output_index": 0},
    )
    _record_native_event(event, _observe(event, state), state)

    response = _reconstruct_native_response(state, model="grok-4.7")
    assert [part["text"] for item in response["output"] for part in item["content"]] == [
        "complete",
    ]
