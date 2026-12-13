import asyncio
import inspect
import json
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from src.llm_api_adapter.errors.llm_api_error import LLMAPIClientError, ProviderError
from src.llm_api_adapter.errors.llm_api_error import LLMAPIAuthorizationError, LLMAPIRateLimitError
from src.llm_api_adapter.llms.transports import SSEEvent
from src.llm_api_adapter.llms.base_client import LLMClientBase
from src.llm_api_adapter.llms.openai.async_client import OpenAIAsyncClient
from src.llm_api_adapter.llms.openai.sync_client import OpenAISyncClient
from src.llm_api_adapter.llms.openai_compatible.async_client import OpenAICompatibleAsyncClient
from src.llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
    _OpenAIGenerationRequest,
)


GENERIC_ROUTE_CASES = (
    (None, None, "chat/completions"),
    ("chat_completions", None, "chat/completions"),
    ("responses", None, "responses"),
    ("responses", "chat_completion", "chat/completions"),
    ("chat_completions", "responses", "responses"),
)


@pytest.mark.unit
def test_openai_clients_inherit_shared_generation_contract():
    for client_class in (
        OpenAICompatibleSyncClient,
        OpenAICompatibleAsyncClient,
        OpenAISyncClient,
        OpenAIAsyncClient,
    ):
        assert issubclass(client_class, LLMClientBase)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("client_class", "factory_name", "is_async"),
    (
        (OpenAICompatibleSyncClient, "_create_sync_client", False),
        (OpenAICompatibleAsyncClient, "_create_async_client", True),
        (OpenAISyncClient, "_create_sync_client", False),
        (OpenAIAsyncClient, "_create_async_client", True),
    ),
)
def test_inherited_client_factory_preserves_concrete_type_and_configuration(
    client_class, factory_name, is_async
):
    client = getattr(client_class, factory_name)(
        api_key="synthetic-key",
        endpoint="https://host.invalid/custom/v1",
        transport="requests",
    )

    assert type(client) is client_class
    assert client.api_key == "synthetic-key"
    assert client.endpoint == "https://host.invalid/custom/v1"
    assert client.transport == "requests"
    assert inspect.iscoroutinefunction(client._generate) is is_async


@pytest.mark.unit
@pytest.mark.parametrize(
    ("client_class", "factory_name"),
    (
        (OpenAISyncClient, "_create_sync_client"),
        (OpenAIAsyncClient, "_create_async_client"),
    ),
)
def test_inherited_client_factory_preserves_native_constructor_defaults(
    client_class, factory_name
):
    client = getattr(client_class, factory_name)(api_key="synthetic-key")

    assert type(client) is client_class
    assert client.endpoint == "https://api.openai.com/v1"
    assert client.transport == "requests"


class _DerivedCompatibleSyncClient(OpenAICompatibleSyncClient):
    pass


class _DerivedCompatibleAsyncClient(OpenAICompatibleAsyncClient):
    pass


@pytest.mark.unit
@pytest.mark.parametrize(
    "api_variant,explicit_method,selected_route", GENERIC_ROUTE_CASES
)
@pytest.mark.parametrize("operation", ("complete", "stream"))
def test_generic_sync_dispatch_uses_connection_selection_without_native_policy(
    monkeypatch, api_variant, explicit_method, selected_route, operation
):
    _guard_native_policy(monkeypatch)
    client = OpenAICompatibleSyncClient(
        api_key="synthetic-key", endpoint="https://host.invalid/proxy/v1"
    )
    client._set_api_variant(api_variant)
    observed = []

    def send(url, payload, timeout):
        observed.append((url, payload, timeout))
        return Mock(json=lambda: {"ok": True})

    def stream(url, payload, timeout):
        observed.append((url, payload, timeout))
        return iter(("event",))

    client._send_request = send
    client._stream_request = stream
    kwargs = {
        "messages": [],
        "max_tokens": 8,
        "temperature": 1.0,
        "vendor_option": {"preserve": "raw"},
        "_openai_api_variant": "responses",
    }
    if operation == "complete":
        method = explicit_method or "complete"
        assert getattr(client, method)("unregistered-model", **kwargs) == {"ok": True}
    else:
        method = f"stream_{explicit_method}" if explicit_method else "stream"
        assert list(getattr(client, method)("unregistered-model", **kwargs)) == [
            "event"
        ]

    if selected_route == "responses":
        payload = {
            "model": "unregistered-model",
            "input": [],
            "max_output_tokens": 8,
            "store": False,
            "vendor_option": {"preserve": "raw"},
            "_openai_api_variant": "responses",
        }
    else:
        payload = {
            "model": "unregistered-model",
            "messages": [],
            "max_completion_tokens": 8,
            "vendor_option": {"preserve": "raw"},
            "_openai_api_variant": "responses",
        }
    if operation == "stream":
        payload["stream"] = True
        if selected_route != "responses":
            payload["stream_options"] = {"include_usage": True}
    assert observed == [
        (
            f"https://host.invalid/proxy/v1/{selected_route}",
            payload,
            None,
        )
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "api_variant,explicit_method,selected_route", GENERIC_ROUTE_CASES
)
@pytest.mark.parametrize("operation", ("complete", "stream"))
@pytest.mark.asyncio
async def test_generic_async_dispatch_uses_connection_selection_without_native_policy(
    monkeypatch, api_variant, explicit_method, selected_route, operation
):
    _guard_native_policy(monkeypatch)
    client = OpenAICompatibleAsyncClient(
        api_key="synthetic-key", endpoint="https://host.invalid/proxy/v1"
    )
    client._set_api_variant(api_variant)
    observed = []

    async def send(url, payload, timeout):
        observed.append((url, payload, timeout))
        return {"ok": True}

    async def stream(url, payload, timeout):
        observed.append((url, payload, timeout))
        yield "event"

    client._send_request = send
    client._stream_request = stream
    kwargs = {
        "messages": [],
        "max_tokens": 8,
        "temperature": 1.0,
        "vendor_option": {"preserve": "raw"},
        "_openai_api_variant": "responses",
    }
    if operation == "complete":
        method = explicit_method or "complete"
        assert await getattr(client, method)("unregistered-model", **kwargs) == {
            "ok": True
        }
    else:
        method = f"stream_{explicit_method}" if explicit_method else "stream"
        assert [
            event
            async for event in getattr(client, method)("unregistered-model", **kwargs)
        ] == ["event"]

    if selected_route == "responses":
        payload = {
            "model": "unregistered-model",
            "input": [],
            "max_output_tokens": 8,
            "store": False,
            "vendor_option": {"preserve": "raw"},
            "_openai_api_variant": "responses",
        }
    else:
        payload = {
            "model": "unregistered-model",
            "messages": [],
            "max_completion_tokens": 8,
            "vendor_option": {"preserve": "raw"},
            "_openai_api_variant": "responses",
        }
    if operation == "stream":
        payload["stream"] = True
        if selected_route != "responses":
            payload["stream_options"] = {"include_usage": True}
    assert observed == [
        (
            f"https://host.invalid/proxy/v1/{selected_route}",
            payload,
            None,
        )
    ]


def _guard_native_policy(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("generic clients must not call native model policy")

    for name in ("model_api_variant", "model_spec_for", "apply_model_request_rules"):
        monkeypatch.setattr(
            f"src.llm_api_adapter.llms.openai.sync_client.{name}", forbidden
        )


@pytest.mark.unit
def test_sync_generate_forwards_selected_operation_and_original_arguments():
    client = OpenAICompatibleSyncClient("key", "https://host.invalid/v1")
    operation = Mock(return_value="completed")

    request = _OpenAIGenerationRequest(operation, timeout=3, kwargs={"messages": []})
    assert client._generate(request) == "completed"
    operation.assert_called_once_with(timeout=3, messages=[])

    stream = iter(("event",))
    operation = Mock(return_value=stream)
    client.stream_responses = operation
    request = {
        "timeout": 3,
        "kwargs": {"messages": []},
        "use_responses_api": True,
    }
    assert client._generate_stream(request) is stream
    operation.assert_called_once_with(timeout=3, messages=[])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_async_generate_forwards_selected_operation_and_original_arguments():
    client = OpenAICompatibleAsyncClient("key", "https://host.invalid/v1")
    operation = AsyncMock(return_value="completed")
    request = _OpenAIGenerationRequest(operation, timeout=3, kwargs={"messages": []})

    assert await client._generate(request) == "completed"
    operation.assert_awaited_once_with(timeout=3, messages=[])

    stream = _async_events("event")
    operation = Mock(return_value=stream)
    client.stream_responses = operation
    request = {
        "timeout": 3,
        "kwargs": {"messages": []},
        "use_responses_api": True,
    }
    assert client._generate_stream(request) is stream
    operation.assert_called_once_with(timeout=3, messages=[])

    with pytest.raises(TypeError, match="multiple values for keyword argument 'timeout'"):
        await client._generate(
            _OpenAIGenerationRequest(
                operation,
                timeout=3,
                kwargs={"timeout": 9},
            )
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("client_class", "is_async"),
    ((OpenAICompatibleSyncClient, False), (OpenAICompatibleAsyncClient, True)),
)
def test_prepared_responses_generation_attaches_safe_failed_diagnostics(
    client_class, is_async
):
    client = client_class("synthetic-key", "https://host.invalid/v1")
    client._set_api_variant("responses")
    response = {
        "status": "failed",
        "error": {"code": 17, "type": "vendor_failure"},
    }
    if is_async:
        async def operation_call(**_kwargs):
            client._set_api_variant("chat_completions")
            return response

        operation = AsyncMock(side_effect=operation_call)
    else:
        def operation_call(**_kwargs):
            client._set_api_variant("chat_completions")
            return response

        operation = Mock(side_effect=operation_call)
    request = _OpenAIGenerationRequest(operation, timeout=3, kwargs={"messages": []})

    async def run_async():
        with pytest.raises(LLMAPIClientError) as caught:
            await client._generate(request)
        return caught.value

    def run_sync():
        with pytest.raises(LLMAPIClientError) as caught:
            client._generate(request)
        return caught.value

    error = asyncio.run(run_async()) if is_async else run_sync()

    assert error.message == (
        "The compatible server returned a malformed Responses response."
    )
    assert error.detail is None
    assert error.args == (
        "The compatible server returned a malformed Responses response.",
    )
    assert error.provider_error == ProviderError(
        http_status=None,
        code=17,
        error_type="vendor_failure",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("response", "raises_client_error"),
    (
        ({"status": "failed"}, True),
        ({"status": "failed", "error": None}, True),
        ({"status": "failed", "error": "invalid"}, True),
        ({"object": "not_response", "status": "failed", "error": {"code": "x"}}, False),
        ({"status": "other", "error": {"code": "x"}}, False),
    ),
)
def test_prepared_responses_generation_classifies_valid_failed_envelopes(
    response, raises_client_error
):
    client = OpenAICompatibleSyncClient("synthetic-key", "https://host.invalid/v1")
    client._set_api_variant("responses")
    operation = Mock(return_value=response)
    request = _OpenAIGenerationRequest(operation, timeout=None, kwargs={})

    if raises_client_error:
        with pytest.raises(LLMAPIClientError) as caught:
            client._generate(request)
        assert caught.value.provider_error is None
        assert caught.value.message == (
            "The compatible server returned a malformed Responses response."
        )
        assert caught.value.detail is None
        assert caught.value.args == (
            "The compatible server returned a malformed Responses response.",
        )
    else:
        assert client._generate(request) is response


@pytest.mark.unit
def test_raw_responses_method_keeps_returning_failed_json_without_classification():
    client = OpenAICompatibleSyncClient("synthetic-key", "https://host.invalid/v1")
    client._set_api_variant("responses")
    response = {"status": "failed", "error": {"code": "quota"}}
    client._send_request = Mock(return_value=SimpleNamespace(json=lambda: response))

    assert client.responses("fixture-model", messages=[]) is response
    assert client.complete("fixture-model", messages=[]) is response


@pytest.mark.unit
@pytest.mark.asyncio
async def test_raw_async_complete_keeps_returning_failed_json_without_classification():
    client = OpenAICompatibleAsyncClient("synthetic-key", "https://host.invalid/v1")
    client._set_api_variant("responses")
    response = {"status": "failed", "error": {"code": "quota"}}
    client._send_request = AsyncMock(return_value=response)

    assert await client.complete("fixture-model", messages=[]) is response


@pytest.mark.unit
@pytest.mark.parametrize(
    ("client_class", "use_responses_api", "method_name"),
    (
        (OpenAICompatibleSyncClient, False, "stream_chat_completion"),
        (OpenAICompatibleSyncClient, True, "stream_responses"),
        (OpenAICompatibleAsyncClient, False, "stream_chat_completion"),
        (OpenAICompatibleAsyncClient, True, "stream_responses"),
    ),
)
def test_generate_stream_uses_preselected_route_without_second_probe(
    client_class, use_responses_api, method_name, monkeypatch
):
    client = client_class("key", "https://host.invalid/v1")
    stream = iter(("event",)) if client_class is OpenAICompatibleSyncClient else _async_events("event")
    operation = Mock(return_value=stream)
    monkeypatch.setattr(client, method_name, operation)
    monkeypatch.setattr(
        client,
        "_should_use_responses_api",
        Mock(side_effect=AssertionError("route must not be selected twice")),
    )

    result = client._generate_stream(
        {
            "timeout": 2,
            "kwargs": {"model": "m"},
            "use_responses_api": use_responses_api,
        }
    )

    assert result is stream
    operation.assert_called_once_with(timeout=2, model="m")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_private_async_stream_closes_inner_source_on_early_close():
    client = OpenAICompatibleAsyncClient("key", "https://host.invalid/v1")
    closed = []

    def fake_stream(url, **kwargs):
        async def events():
            try:
                yield SSEEvent(event="content", data={})
                yield SSEEvent(event="unread", data={})
            finally:
                closed.append(True)

        return events()

    client._get_async_stream_request = fake_stream
    stream = client._stream_request("https://host.invalid/v1/chat/completions", {}, 5)

    assert (await stream.__anext__()).event == "content"
    await stream.aclose()
    assert closed == [True]


async def _async_events(event):
    yield event


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "method_name", "client_class"),
    (
        ("sync", "stream_chat_completion", OpenAICompatibleSyncClient),
        ("sync", "stream_responses", OpenAICompatibleSyncClient),
        ("async", "stream_chat_completion", OpenAICompatibleAsyncClient),
        ("async", "stream_responses", OpenAICompatibleAsyncClient),
        ("sync", "stream_chat_completion", _DerivedCompatibleSyncClient),
        ("async", "stream_chat_completion", _DerivedCompatibleAsyncClient),
    ),
)
def test_compatible_direct_stream_binds_request_before_first_read(
    mode, method_name, client_class
):
    import asyncio

    client = client_class("original-key", "https://host.invalid/proxy/v1")
    observed = []

    if mode == "sync":
        class FakeTransport:
            def post_sse(self, request, **kwargs):
                observed.append(request)

                class Source:
                    def __iter__(self):
                        return self

                    def __next__(self):
                        raise StopIteration

                    def close(self):
                        pass

                return Source()

        client._sync_transport = FakeTransport()
    else:
        async def fake_stream(url, **kwargs):
            observed.append((url, kwargs))
            if False:
                yield None

        client._get_async_stream_request = fake_stream

    nested = {"vendor": ["before"]}
    kwargs = {"messages": [], "vendor_option": nested}
    stream = getattr(client, method_name)("model-id", timeout=7, **kwargs)
    client.api_key = "changed-key"
    client.endpoint = "https://changed.invalid/v2"
    nested["vendor"].append("after")
    assert observed == []

    if mode == "sync":
        list(stream)
        request = observed[0]
        url, headers, payload, timeout = request.url, request.headers, request.payload, request.timeout
    else:
        async def consume():
            async for _ in stream:
                pass

        asyncio.run(consume())
        url, options = observed[0]
        headers, payload, timeout = options["headers"], options["payload"], options["timeout"]

    resource = "responses" if method_name == "stream_responses" else "chat/completions"
    assert url == f"https://host.invalid/proxy/v1/{resource}"
    assert headers["Authorization"] == "Bearer original-key"
    assert payload["vendor_option"] == {"vendor": ["before"]}
    assert payload["stream"] is True
    assert timeout == 7


@pytest.mark.unit
@pytest.mark.parametrize(
    ("client_class", "mode"),
    ((OpenAISyncClient, "sync"), (OpenAIAsyncClient, "async")),
)
def test_inherited_native_direct_stream_binds_at_call_without_eager_http(
    client_class, mode
):
    import asyncio

    client = client_class("original-key")
    observed = []
    if mode == "sync":
        class FakeTransport:
            def post_sse(self, request, **kwargs):
                observed.append(request)

                class Source:
                    def __iter__(self):
                        return self

                    def __next__(self):
                        raise StopIteration

                    def close(self):
                        pass

                return Source()

        client._sync_transport = FakeTransport()
    else:
        async def fake_stream(url, **kwargs):
            observed.append((url, kwargs))
            if False:
                yield None

        client._get_async_stream_request = fake_stream

    events = client.stream_chat_completion(
        "gpt-4o", timeout=7, messages=[], max_tokens=8
    )
    client.api_key = "changed-key"
    client.endpoint = "https://changed.invalid/v2"
    assert observed == []

    if mode == "sync":
        list(events)
        request = observed[0]
        url, headers, payload, timeout = (
            request.url,
            request.headers,
            request.payload,
            request.timeout,
        )
    else:
        async def consume():
            async for _ in events:
                pass

        asyncio.run(consume())
        url, options = observed[0]
        headers = options["headers"]
        payload = options["payload"]
        timeout = options["timeout"]

    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer original-key"
    assert payload == {
        "model": "gpt-4o",
        "messages": [],
        "max_tokens": 8,
        "stream": True,
    }
    assert timeout == 7


@pytest.mark.unit
def test_native_sync_global_patch_points_still_control_shared_execution(monkeypatch):
    transport = object()
    factory = Mock(return_value=transport)
    monkeypatch.setattr("src.llm_api_adapter.llms.openai.sync_client.create_sync_transport", factory)
    variant = Mock(return_value="chat_completions")
    rules = Mock(return_value=({"model": "gpt-4o", "messages": []}, []))
    monkeypatch.setattr("src.llm_api_adapter.llms.openai.sync_client.model_api_variant", variant)
    monkeypatch.setattr("src.llm_api_adapter.llms.openai.sync_client.apply_model_request_rules", rules)
    client = OpenAISyncClient(api_key="synthetic-key")
    async_client = OpenAIAsyncClient(api_key="synthetic-key")
    assert client._sync_transport is transport
    assert async_client._sync_transport is transport
    assert factory.call_count == 2
    client._send_request = Mock(return_value=Mock(json=lambda: {"ok": True}))
    assert client.complete("gpt-4o", messages=[]) == {"ok": True}
    variant.assert_called_once_with("openai", "gpt-4o")
    rules.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_native_async_class_override_controls_shared_execution(monkeypatch):
    variant = Mock(return_value="chat_completions")
    rules = Mock(return_value=({"model": "gpt-4o", "messages": []}, []))
    request = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr("src.llm_api_adapter.llms.openai.sync_client.model_api_variant", variant)
    monkeypatch.setattr("src.llm_api_adapter.llms.openai.sync_client.apply_model_request_rules", rules)
    monkeypatch.setattr(
        OpenAIAsyncClient,
        "_get_async_request",
        request,
    )
    client = OpenAIAsyncClient(api_key="synthetic-key")
    assert await client.complete("gpt-4o", messages=[]) == {"ok": True}
    variant.assert_called_once_with("openai", "gpt-4o")
    rules.assert_called_once()
    request.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_native_async_chat_completions_stream_uses_native_route_and_options():
    client = OpenAIAsyncClient(api_key="synthetic-key")
    observed = []

    async def stream(url, payload, timeout):
        observed.append((url, payload))
        yield "event"

    client._stream_request = stream

    assert [
        event
        async for event in client.stream(
            "gpt-4o", messages=[], max_tokens=8, temperature=1.0
        )
    ] == ["event"]
    assert observed == [
        (
            "https://api.openai.com/v1/chat/completions",
            {
                "model": "gpt-4o",
                "messages": [],
                "max_tokens": 8,
                "temperature": 1.0,
                "stream": True,
            },
        )
    ]


@pytest.mark.unit
@pytest.mark.parametrize("client_class", (OpenAISyncClient, OpenAIAsyncClient))
def test_native_http_parse_fallback_warning_maps_expected_error(monkeypatch, client_class):
    client = client_class(api_key="synthetic-key")
    response = Mock(status_code=400)
    response.json.side_effect = ValueError("malformed")
    error = Mock(response=response)
    warning = Mock()
    monkeypatch.setattr(
        "src.llm_api_adapter.llms.openai.sync_client.logger",
        SimpleNamespace(warning=warning),
    )

    with pytest.raises(LLMAPIClientError, match="Mock"):
        client._handle_http_error(error)
    warning.assert_called_once()
    assert warning.call_args.args[0] == "Failed to parse error response: %s"
    assert str(warning.call_args.args[1]) == "malformed"


@pytest.mark.unit
def test_malformed_http_error_object_keeps_parse_warning_and_fallback_detail():
    client = OpenAICompatibleSyncClient(api_key="synthetic-key", endpoint="https://host.invalid/v1")
    response = Mock(status_code=400)
    response.json.return_value = {"error": []}
    http_error = Mock(response=response)
    warning = Mock()
    client._warn_http_parse_fallback = warning

    with pytest.raises(LLMAPIClientError) as caught:
        client._handle_http_error(http_error)

    warning.assert_called_once()
    assert caught.value.detail == str(http_error)


@pytest.mark.unit
def test_httpx_status_error_uses_its_request_when_response_request_is_unbound():
    request = httpx.Request(
        "POST",
        "https://host.invalid/v1/chat/completions",
        headers={"Authorization": "Bearer prepared-key-A"},
    )
    response = httpx.Response(
        400,
        json={
            "error": {
                "code": "prepared-key-A",
                "type": "prepared-key-A",
                "message": "failure",
            }
        },
    )
    error = httpx.HTTPStatusError("rejected", request=request, response=response)
    client = OpenAICompatibleSyncClient("mutated-key-B", "https://host.invalid/v1")

    with pytest.raises(LLMAPIClientError) as caught:
        client._handle_http_error(error)

    diagnostics = caught.value.provider_error
    assert diagnostics.http_status == 400
    assert diagnostics.code is None
    assert diagnostics.error_type is None
    assert caught.value.detail == "failure"


@pytest.mark.unit
def test_class_level_stream_error_override_remains_callable(monkeypatch):
    observed = []

    def override(_self, event):
        observed.append(event)

    monkeypatch.setattr(OpenAICompatibleSyncClient, "_handle_stream_error", override)
    client = OpenAICompatibleSyncClient("prepared-key-A", "https://host.invalid/v1")
    request = client._create_stream_transport_request(
        "https://host.invalid/v1/chat/completions", {}, None
    )
    event = SSEEvent(event="error", data={"error": {"message": "failure"}})

    client._stream_error_handler_for_request(request)(event)

    assert observed == [event]


@pytest.mark.unit
@pytest.mark.parametrize("client_class", (OpenAICompatibleSyncClient, OpenAISyncClient))
def test_http_error_attaches_independent_safe_diagnostics_without_formatter(client_class):
    from urllib.parse import quote

    key = "synthetic-secret/credential"
    client = client_class(api_key=key, endpoint="https://user:pass@host.invalid/v1")
    code = f"unknown-{quote(key, safe='')}"
    response = Mock(status_code=400)
    response.json.return_value = {
        "error": {
            "code": code,
            "type": f"https://user:pass@provider.invalid/?token={key}",
            "message": "failure",
        }
    }
    error = Mock(response=response)

    with pytest.raises(LLMAPIClientError) as caught:
        client._handle_http_error(error)

    diagnostics = caught.value.provider_error
    assert diagnostics.http_status == 400
    assert diagnostics.code is None
    assert diagnostics.error_type is None
    assert caught.value.detail == "failure"

    response.json.return_value["error"]["code"] = 123456
    client.api_key = "123456"
    with pytest.raises(LLMAPIClientError) as caught_numeric_key:
        client._handle_http_error(error)
    assert caught_numeric_key.value.provider_error.code is None

    client._set_diagnostic_formatter(lambda value: value.upper())
    client.api_key = "another-key"
    response.json.return_value["error"] = {
        "code": "safe_unknown_code",
        "type": "safe_unknown_type",
        "message": "failure",
    }
    with pytest.raises(LLMAPIClientError) as caught_formatter:
        client._handle_http_error(error)
    assert caught_formatter.value.provider_error.code is None
    assert caught_formatter.value.provider_error.error_type is None


@pytest.mark.unit
@pytest.mark.parametrize("client_class", (OpenAICompatibleSyncClient, OpenAISyncClient))
def test_sse_error_attaches_safe_diagnostics_and_ignores_invalid_types(client_class):
    client = client_class(api_key="synthetic-secret", endpoint="https://host.invalid/v1")
    event = SSEEvent(
        event="error",
        data={
            "type": "response.failed",
            "error": {"code": True, "type": {"invalid": "shape"}, "message": "failure"},
        },
    )

    with pytest.raises(LLMAPIClientError) as caught:
        client._handle_stream_error(event)

    diagnostics = caught.value.provider_error
    assert diagnostics.http_status is None
    assert diagnostics.code is None
    assert diagnostics.error_type is None
    assert caught.value.detail == "failure"

    client = client_class(
        api_key="synthetic-secret", endpoint="https://host.invalid/v1"
    )
    event.data["error"] = {
        "code": "https://user:pass@provider.invalid/path?token=synthetic-secret",
        "type": "synthetic-secret-type",
        "message": "failure",
    }
    with pytest.raises(LLMAPIClientError) as caught_safe_unknown:
        client._handle_stream_error(event)
    diagnostics = caught_safe_unknown.value.provider_error
    assert diagnostics.code is None
    assert diagnostics.error_type is None

    event.data["error"].update(
        code="fixture_unknown_code", type="fixture_unknown_type"
    )
    with pytest.raises(LLMAPIClientError) as caught_safe_values:
        client._handle_stream_error(event)
    diagnostics = caught_safe_values.value.provider_error
    assert diagnostics.code == "fixture_unknown_code"
    assert diagnostics.error_type == "fixture_unknown_type"


@pytest.mark.unit
def test_openai_error_policy_keeps_status_and_effective_type_priority():
    from src.llm_api_adapter.adapters.openai_compatible.errors import OPENAI_COMPATIBLE_ERROR_RULES
    client = OpenAICompatibleSyncClient._create_sync_client(
        api_key="synthetic-key",
        endpoint="https://host.invalid/v1",
        error_rules=OPENAI_COMPATIBLE_ERROR_RULES,
    )
    response = Mock(status_code=400)
    response.json.return_value = {
        "error": {
            "code": "RateLimitError",
            "type": "InvalidAuthenticationError",
            "message": "failure",
        }
    }
    with pytest.raises(LLMAPIAuthorizationError):
        client._handle_http_error(Mock(response=response))

    response.status_code = 429
    with pytest.raises(LLMAPIRateLimitError):
        client._handle_http_error(Mock(response=response))


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_class", "mode"),
    (
        (OpenAICompatibleSyncClient, "sync"),
        (OpenAICompatibleAsyncClient, "async"),
        (OpenAISyncClient, "sync"),
        (OpenAIAsyncClient, "async"),
    ),
)
@pytest.mark.parametrize("nested_failure", (False, True), ids=("generic-sse", "response-failed"))
async def test_prepared_stream_credential_binds_error_diagnostics(
    monkeypatch, client_class, mode, nested_failure
):
    request_auth = []
    code = "prepared-key-A"
    failure = (
        {"type": "response.failed", "response": {"error": {"code": code, "type": code, "message": "failure"}}}
        if nested_failure
        else {"error": {"code": code, "type": code, "message": "failure"}}
    )
    event_name = "response.failed" if nested_failure else "error"
    wire = f"event: {event_name}\ndata: {json.dumps(failure)}\n\n"

    def handler(request):
        request_auth.append(request.headers.get("Authorization"))
        return httpx.Response(200, content=wire, request=request)

    if mode == "sync":
        real_client = httpx.Client

        def make_client():
            return real_client(transport=httpx.MockTransport(handler))

        monkeypatch.setattr(httpx, "Client", make_client)
    else:
        real_client = httpx.AsyncClient

        def make_client():
            return real_client(transport=httpx.MockTransport(handler))

        monkeypatch.setattr(httpx, "AsyncClient", make_client)

    client = client_class("prepared-key-A", "https://host.invalid/v1", transport="httpx")
    stream = client.stream_chat_completion("model", messages=[])
    client.api_key = "mutated-key-B"

    with pytest.raises(LLMAPIClientError) as caught:
        if mode == "sync":
            list(stream)
        else:
            async for _ in stream:
                pass

    assert request_auth == ["Bearer prepared-key-A"]
    diagnostics = caught.value.provider_error
    assert diagnostics.http_status is None
    assert diagnostics.code is None
    assert diagnostics.error_type is None
    assert caught.value.detail == "failure"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_class", "mode"),
    (
        (OpenAICompatibleSyncClient, "sync"),
        (OpenAICompatibleAsyncClient, "async"),
        (OpenAISyncClient, "sync"),
        (OpenAIAsyncClient, "async"),
    ),
)
async def test_http_diagnostics_use_prepared_request_credential(
    monkeypatch, client_class, mode
):
    request_auth = []
    code = "prepared-key-A"

    def handler(request):
        request_auth.append(request.headers.get("Authorization"))
        return httpx.Response(
            400,
            json={"error": {"code": code, "type": code, "message": "failure"}},
            request=request,
        )

    if mode == "sync":
        real_client = httpx.Client

        def make_client():
            return real_client(transport=httpx.MockTransport(handler))

        monkeypatch.setattr(httpx, "Client", make_client)
    else:
        real_client = httpx.AsyncClient

        def make_client():
            return real_client(transport=httpx.MockTransport(handler))

        monkeypatch.setattr(httpx, "AsyncClient", make_client)

    client = client_class("prepared-key-A", "https://host.invalid/v1", transport="httpx")
    stream = client.stream_chat_completion("model", messages=[])
    client.api_key = "mutated-key-B"

    with pytest.raises(LLMAPIClientError) as caught:
        if mode == "sync":
            list(stream)
        else:
            async for _ in stream:
                pass

    assert request_auth == ["Bearer prepared-key-A"]
    diagnostics = caught.value.provider_error
    assert diagnostics.http_status == 400
    assert diagnostics.code is None
    assert diagnostics.error_type is None
    assert caught.value.detail == "failure"


@pytest.mark.unit
def test_native_model_spec_patch_point_remains_live(monkeypatch):
    import src.llm_api_adapter.llms.openai.sync_client as native_sync

    original = native_sync.model_spec_for
    lookup = Mock(wraps=original)
    monkeypatch.setattr(native_sync, "model_spec_for", lookup)
    assert OpenAISyncClient._fallback_reasoning_effort_for_none("gpt-6-astra") == "low"
    lookup.assert_called_once_with("openai", "gpt-6-astra")


@pytest.mark.unit
def test_native_constructor_signatures_defaults_and_positional_calls():
    for client_class in (OpenAISyncClient, OpenAIAsyncClient):
        parameters = inspect.signature(client_class).parameters
        assert list(parameters) == ["api_key", "endpoint", "transport"]
        assert parameters["api_key"].annotation is str
        assert parameters["endpoint"].annotation is str
        assert parameters["transport"].annotation is str
        assert parameters["endpoint"].default == "https://api.openai.com/v1"
        assert parameters["transport"].default == "requests"
    assert OpenAISyncClient("key", "https://custom.invalid/v1", "requests").endpoint == "https://custom.invalid/v1"
    positional_async = OpenAIAsyncClient("key", "https://custom.invalid/v1", "requests")
    assert positional_async.endpoint == "https://custom.invalid/v1"
    assert positional_async.transport == "requests"
    native_fields = [item.name for item in fields(OpenAISyncClient)]
    assert native_fields.count("_api_variant_override") == 1
    assert "_api_variant" not in native_fields
    assert issubclass(OpenAIAsyncClient, OpenAISyncClient)
