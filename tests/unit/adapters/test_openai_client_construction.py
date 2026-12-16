import asyncio
import json
from dataclasses import is_dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from src.llm_api_adapter.adapters.openai.adapter import OpenAIAdapter
from src.llm_api_adapter.adapters.openai_compatible.adapter import (
    OpenAICompatibleAdapter,
)
from src.llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from src.llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
)
from src.llm_api_adapter.adapters.openai_compatible.common.adapter import (
    _OpenAIExecutionMixin,
)
from src.llm_api_adapter.adapters.openai_compatible.common.payloads import (
    _OpenAICompatiblePayloadMixin,
)
from src.llm_api_adapter.adapters.openai.payloads import (
    _OpenAIPayloadMixin,
    _apply_cache_usage as native_apply_cache_usage,
    _cache_token_counts as native_cache_token_counts,
    _token_count as native_token_count,
)
from src.llm_api_adapter.adapters.openai.streaming import _OpenAIStreamingMixin
from src.llm_api_adapter.adapters.openai_compatible.chat_completions.payloads import (
    _ChatCompletionsPayloadMixin,
)
from src.llm_api_adapter.adapters.openai_compatible.chat_completions.streaming import (
    _ChatCompletionsStreamingMixin,
)
from src.llm_api_adapter.adapters.openai_compatible.responses.payloads import (
    _ResponsesPayloadMixin,
)
from src.llm_api_adapter.adapters.openai_compatible.responses.streaming import (
    _ResponsesStreamState,
    _ResponsesStreamingMixin,
)
from src.llm_api_adapter.adapters.openai_compatible.common.usage import (
    _apply_cache_usage,
    _cache_token_counts,
    _token_count,
)
from src.llm_api_adapter.adapters.base_adapter import LLMAdapterBase
from src.llm_api_adapter.adapters.openai_adapter import (
    OpenAIAsyncClient,
    OpenAISyncClient,
)
from src.llm_api_adapter.llms.streaming import SSEEvent
from src.llm_api_adapter.models.messages.chat_message import UserMessage
from tests.fixtures.openai_compatible import text_response, text_sse_lines


def _response(model, content="complete"):
    if model == "gpt-5.2":
        return {
            "model": model,
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": content}],
            }],
        }
    return text_response("complete", model=model)


def _events(model):
    if model == "gpt-5.2":
        return iter([
            SSEEvent(
                event="response.output_text.delta",
                data={"type": "response.output_text.delta", "delta": "stream"},
            ),
            SSEEvent(
                event="response.completed",
                data={"type": "response.completed", "response": {
                    **_response(model, content="stream"), "status": "completed",
                }},
            ),
        ])
    events = (
        json.loads(line[6:])
        for line in text_sse_lines("stream")
        if line.startswith("data: {")
    )
    return (SSEEvent(event=None, data=event) for event in events)


class _SyncClient:
    def __init__(self, model):
        self.model = model
        self.responses_api = model == "gpt-5.2"
        self.completed_routes = []
        self.streamed_routes = []
        self.generation_requests = []
        self.stream_requests = []

    def _should_use_responses_api(self, model):
        return self.responses_api

    def complete(self, *, timeout=None, **params):
        self.completed_routes.append("responses" if self.responses_api else "chat")
        return _response(self.model)

    def _generate(self, request):
        self.generation_requests.append(request)
        return request.operation(timeout=request.timeout, **request.kwargs)

    def stream(self, *, timeout=None, **params):
        self.streamed_routes.append("responses" if self.responses_api else "chat")
        return _events(self.model)

    def _generate_stream(self, request):
        self.stream_requests.append(request)
        return self.stream(timeout=request["timeout"], **request["kwargs"])


class _AsyncClient(_SyncClient):
    async def complete(self, *, timeout=None, **params):
        self.completed_routes.append("responses" if self.responses_api else "chat")
        return _response(self.model)

    async def _generate(self, request):
        self.generation_requests.append(request)
        return await request.operation(timeout=request.timeout, **request.kwargs)

    def stream(self, *, timeout=None, **params):
        self.streamed_routes.append("responses" if self.responses_api else "chat")

        async def events():
            for event in _events(self.model):
                yield event

        return events()


class _HookedAdapter(OpenAIAdapter):
    def __init__(self, *, api_key, model, transport="requests"):
        super().__init__(api_key=api_key, model=model, transport=transport)
        self.sync_creations = []
        self.async_creations = []
        self.sync_client = _SyncClient(self.model)
        self.async_client = _AsyncClient(self.model)

    def _create_sync_client(self):
        self.sync_creations.append(True)
        return self.sync_client

    def _create_async_client(self):
        self.async_creations.append(True)
        return self.async_client


@pytest.fixture(autouse=True)
def reject_default_client_use(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError(
            "construction hook bypassed; canonical client must not run"
        )

    monkeypatch.setattr(OpenAISyncClient, "complete", fail)
    monkeypatch.setattr(OpenAISyncClient, "stream", fail)
    monkeypatch.setattr(OpenAIAsyncClient, "complete", AsyncMock(side_effect=fail))
    monkeypatch.setattr(OpenAIAsyncClient, "stream", fail)
    monkeypatch.setattr(OpenAICompatibleSyncClient, "complete", fail)
    monkeypatch.setattr(OpenAICompatibleSyncClient, "stream", fail)
    monkeypatch.setattr(OpenAICompatibleAsyncClient, "complete", AsyncMock(side_effect=fail))
    monkeypatch.setattr(OpenAICompatibleAsyncClient, "stream", fail)


@pytest.mark.unit
def test_sync_chat_uses_overridden_construction_hook_for_legacy_route():
    adapter = _HookedAdapter(api_key="test-key", model="gpt-4o")

    response = adapter.chat([UserMessage("hi")])

    assert response.content == "complete"
    assert adapter.sync_creations == [True]
    assert adapter.sync_client.completed_routes == ["chat"]
    assert len(adapter.sync_client.generation_requests) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_async_chat_uses_overridden_construction_hook_for_responses_route():
    adapter = _HookedAdapter(api_key="test-key", model="gpt-5.2")

    response = await adapter.achat([UserMessage("hi")])

    assert response.content == "complete"
    assert adapter.async_creations == [True]
    assert adapter.async_client.completed_routes == ["responses"]
    assert len(adapter.async_client.generation_requests) == 1


@pytest.mark.unit
def test_sync_stream_uses_overridden_construction_hook_for_responses_route():
    adapter = _HookedAdapter(api_key="test-key", model="gpt-5.2")
    completed = []

    chunks = list(
        adapter.stream_chat(
            [UserMessage("hi")],
            on_done=lambda response: completed.append(response.content),
        )
    )

    assert chunks == ["stream"]
    assert completed == ["stream"]
    assert adapter.sync_creations == [True]
    assert adapter.sync_client.streamed_routes == ["responses"]
    assert len(adapter.sync_client.stream_requests) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_async_stream_uses_overridden_construction_hook_for_legacy_route():
    adapter = _HookedAdapter(api_key="test-key", model="gpt-4o")
    chunks = []

    async for chunk in adapter.astream_chat([UserMessage("hi")]):
        chunks.append(chunk)

    assert chunks == ["stream"]
    assert adapter.async_creations == [True]
    assert adapter.async_client.streamed_routes == ["chat"]
    assert len(adapter.async_client.stream_requests) == 1


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_default_sync_hook_preserves_client_defaults_and_transport(transport):
    adapter = OpenAIAdapter(api_key="test-key", model="gpt-4o", transport=transport)

    client = adapter._create_sync_client()

    assert type(client) is OpenAISyncClient
    assert client.api_key == "test-key"
    assert client.endpoint == "https://api.openai.com/v1"
    assert client.transport == transport


@pytest.mark.unit
def test_default_async_hook_preserves_official_client_defaults():
    adapter = OpenAIAdapter(api_key="test-key", model="gpt-4o", transport="httpx")

    client = adapter._create_async_client()

    assert type(client) is OpenAIAsyncClient
    assert client.api_key == "test-key"
    assert client.endpoint == "https://api.openai.com/v1"
    assert client.transport == "requests"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("adapter_type", "sync_client_type", "async_client_type", "endpoint", "transport"),
    [
        (OpenAIAdapter, OpenAISyncClient, OpenAIAsyncClient, None, "requests"),
        (OpenAIAdapter, OpenAISyncClient, OpenAIAsyncClient, None, "httpx"),
        (
            OpenAICompatibleAdapter,
            OpenAICompatibleSyncClient,
            OpenAICompatibleAsyncClient,
            "https://example.test/v1",
            "requests",
        ),
        (
            OpenAICompatibleAdapter,
            OpenAICompatibleSyncClient,
            OpenAICompatibleAsyncClient,
            "https://example.test/v1",
            "httpx",
        ),
    ],
)
def test_adapter_factories_use_matching_client_class_factories(
    adapter_type, sync_client_type, async_client_type, endpoint, transport
):
    options = {"api_key": "test-key", "model": "gpt-4o", "transport": transport}
    if endpoint is not None:
        options["base_url"] = endpoint
    adapter = adapter_type(**options)

    with (
        patch.object(
            sync_client_type,
            "_create_sync_client",
            wraps=sync_client_type._create_sync_client,
        ) as sync_factory,
        patch.object(
            async_client_type,
            "_create_async_client",
            wraps=async_client_type._create_async_client,
        ) as async_factory,
    ):
        adapter._create_sync_client()
        adapter._create_async_client()

    expected_sync = {"api_key": "test-key", "transport": transport}
    expected_async = {"api_key": "test-key"}
    expected_sync["error_rules"] = adapter.error_rules
    expected_async["error_rules"] = adapter.error_rules
    if endpoint is not None:
        expected_sync["endpoint"] = endpoint
        expected_async["endpoint"] = endpoint
    sync_factory.assert_called_once_with(**expected_sync)
    async_factory.assert_called_once_with(**expected_async)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("adapter_type", "sync_type", "async_type"),
    [
        (OpenAIAdapter, OpenAISyncClient, OpenAIAsyncClient),
        (
            OpenAICompatibleAdapter,
            OpenAICompatibleSyncClient,
            OpenAICompatibleAsyncClient,
        ),
    ],
)
@pytest.mark.parametrize(
    "async_mode,streaming",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_production_dispatch_uses_factory_result_prepared_operation(
    adapter_type, sync_type, async_type, async_mode, streaming
):
    """Exercise each adapter path through its real client-class factory result."""
    options = {"api_key": "test-key", "model": "gpt-4o"}
    if adapter_type is OpenAICompatibleAdapter:
        options["base_url"] = "https://example.test/v1"
    adapter = adapter_type(**options)
    client_type = async_type if async_mode else sync_type
    factory_name = "_create_async_client" if async_mode else "_create_sync_client"
    original_factory = getattr(client_type, factory_name)
    client_holder = []
    generate = (
        AsyncMock(return_value=_response("gpt-4o"))
        if async_mode
        else Mock(return_value=_response("gpt-4o"))
    )
    if streaming and async_mode:
        async def events():
            for event in _events("gpt-4o"):
                yield event

        generate_stream = Mock(return_value=events())
    else:
        generate_stream = Mock(return_value=_events("gpt-4o"))

    def factory(**kwargs):
        client = original_factory(**kwargs)
        client._generate = generate
        client._generate_stream = generate_stream
        client_holder.append(client)
        return client

    with patch.object(client_type, factory_name, side_effect=factory) as factory_mock:
        method_name = ("a" if async_mode else "") + (
            "stream_chat" if streaming else "chat"
        )
        result = getattr(adapter, method_name)([UserMessage("hi")])
        if async_mode:
            if streaming:
                async def collect():
                    return [chunk async for chunk in result]

                result = asyncio.run(collect())
            else:
                result = asyncio.run(result)
        if streaming and not async_mode:
            result = list(result)

    if streaming:
        assert result == ["stream"]
    else:
        assert result.content == "complete"
    selected = generate_stream if streaming else generate
    unused = generate if streaming else generate_stream

    factory_mock.assert_called_once()
    assert len(client_holder) == 1
    selected.assert_called_once()
    assert len(selected.call_args.args) == 1
    unused.assert_not_called()
    selected_name = "_generate_stream" if streaming else "_generate"
    assert getattr(client_holder[0], selected_name) is selected


@pytest.mark.unit
def test_native_and_compatible_adapters_share_neutral_execution_owner():
    assert is_dataclass(OpenAIAdapter)
    assert is_dataclass(OpenAICompatibleAdapter)
    assert OpenAIAdapter.__bases__ == (OpenAICompatibleAdapter,)
    assert issubclass(OpenAIAdapter, LLMAdapterBase)
    assert issubclass(OpenAICompatibleAdapter, LLMAdapterBase)
    assert not issubclass(OpenAICompatibleAdapter, OpenAIAdapter)

    for name in ("chat", "achat", "stream_chat", "astream_chat", "_astream_chat"):
        owner_method = getattr(_OpenAIExecutionMixin, name)
        assert getattr(OpenAIAdapter, name) is owner_method
        assert getattr(OpenAICompatibleAdapter, name) is owner_method
        assert name not in OpenAIAdapter.__dict__


@pytest.mark.unit
def test_native_and_compatible_adapters_share_chat_protocol_owners_and_usage_helpers():
    assert issubclass(_OpenAICompatiblePayloadMixin, _ChatCompletionsPayloadMixin)
    assert issubclass(_OpenAIPayloadMixin, _OpenAICompatiblePayloadMixin)
    assert issubclass(_OpenAIStreamingMixin, _ChatCompletionsStreamingMixin)

    for name in (
        "_build_chat_params",
        "_build_stream_params",
        "_parse_chat_response",
    ):
        owner_method = getattr(_OpenAICompatiblePayloadMixin, name)
        assert getattr(OpenAIAdapter, name) is owner_method
        assert getattr(OpenAICompatibleAdapter, name) is owner_method

    for name in (
        "_build_chat_completions_params",
        "_map_tools_to_openai",
        "_map_tool_choice_to_openai",
    ):
        owner_method = getattr(_ChatCompletionsPayloadMixin, name)
        assert getattr(OpenAIAdapter, name) is owner_method
        assert getattr(OpenAICompatibleAdapter, name) is owner_method

    # Compatible mode keeps its validation overrides as dynamic hooks around
    # these shared implementations.
    assert OpenAIAdapter._normalize_chat_completions_response is (
        _ChatCompletionsPayloadMixin._normalize_chat_completions_response
    )
    assert OpenAIAdapter._validate_chat_completions_stream_event is (
        _ChatCompletionsPayloadMixin._validate_chat_completions_stream_event
    )
    assert OpenAICompatibleAdapter._normalize_chat_completions_response is not (
        _ChatCompletionsPayloadMixin._normalize_chat_completions_response
    )
    assert OpenAICompatibleAdapter._validate_chat_completions_stream_event is not (
        _ChatCompletionsPayloadMixin._validate_chat_completions_stream_event
    )

    for name in (
        "_consume_chat_completions_stream_async",
        "_consume_chat_completions_stream",
        "_update_legacy_stream_metadata",
        "_consume_legacy_stream_choice",
        "_accumulate_legacy_tool_calls",
        "_build_legacy_stream_response",
    ):
        owner_method = getattr(_ChatCompletionsStreamingMixin, name)
        assert getattr(OpenAIAdapter, name) is owner_method
        assert getattr(OpenAICompatibleAdapter, name) is owner_method

    assert native_token_count is _token_count
    assert native_cache_token_counts is _cache_token_counts
    assert native_apply_cache_usage is _apply_cache_usage
    assert _OpenAIStreamingMixin._token_count is _token_count
    assert OpenAIAdapter._token_count is _token_count
    assert OpenAIAdapter._token_count(7) == 7


@pytest.mark.unit
def test_native_responses_protocol_owners_keep_policy_and_eof_native():
    from src.llm_api_adapter.adapters.openai import streaming as native_streaming

    assert _OpenAICompatiblePayloadMixin.__bases__ == (
        _ChatCompletionsPayloadMixin,
        _ResponsesPayloadMixin,
    )
    assert _OpenAIPayloadMixin.__bases__ == (_OpenAICompatiblePayloadMixin,)
    assert _OpenAIStreamingMixin.__bases__ == (
        _ChatCompletionsStreamingMixin,
        _ResponsesStreamingMixin,
    )
    assert OpenAIAdapter._map_tools_to_openai_responses is (
        _ResponsesPayloadMixin._map_tools_to_openai_responses
    )
    assert OpenAIAdapter._map_tool_choice_to_openai_responses is (
        _ResponsesPayloadMixin._map_tool_choice_to_openai_responses
    )
    assert OpenAIAdapter._normalize_responses_response is (
        _ResponsesPayloadMixin._normalize_responses_response
    )
    assert OpenAIAdapter._consume_responses_stream_event is (
        _ResponsesStreamingMixin._consume_responses_stream_event
    )
    assert OpenAIAdapter._responses_input_for_request is (
        _OpenAIPayloadMixin._responses_input_for_request
    )
    assert OpenAIAdapter._build_responses_stream_response is (
        _OpenAIStreamingMixin._build_responses_stream_response
    )
    assert native_streaming._ResponsesStreamState is _ResponsesStreamState
    assert native_streaming._cache_token_counts is _cache_token_counts
    assert not hasattr(OpenAICompatibleAdapter, "_build_responses_stream_response")

    adapter = OpenAIAdapter(api_key="key", model="gpt-5.2", is_reasoning=True)
    with patch.object(
        adapter,
        "_resolve_reasoning_level",
        Mock(return_value=SimpleNamespace(provider_value="high")),
    ) as resolve_level:
        assert adapter._resolve_protocol_reasoning_effort(None) == "none"
        resolve_level.assert_not_called()
        assert adapter._resolve_protocol_reasoning_effort("high") == "high"
        resolve_level.assert_called_once_with("high")

    with patch.object(
        _OpenAIStreamingMixin,
        "_token_count",
        staticmethod(lambda value: 7 if value == 1 else None),
    ):
        usage = OpenAIAdapter._normalize_stream_usage(
            {"input_tokens": 1, "output_tokens": 1},
            input_field="input_tokens",
            output_field="output_tokens",
        )
    assert usage.input_tokens == 7
    assert usage.output_tokens == 7
