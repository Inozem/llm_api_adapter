"""Raw synchronous Anthropic Messages connection client contracts."""

from __future__ import annotations

from unittest.mock import Mock
import json

import httpx
import pytest
import requests
import requests_mock

from src.llm_api_adapter.errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
)
from src.llm_api_adapter.errors.config_errors import LLMConfigError
from src.llm_api_adapter.llms.transports import SSEEvent
from tests.fixtures.anthropic_compatible import messages_response


ROOT = "https://gateway.example/prefix/v9/"
KEY = "synthetic-compatible-key"
MODEL = "unregistered-messages-model"
MESSAGES = [{"role": "user", "content": "hello"}]
MESSAGE_URL = ROOT.rstrip("/") + "/messages"
REAL_HTTPX_CLIENT = httpx.Client
_UNSET = object()


def _client(transport="requests", **kwargs):
    # Deliberately lazy: these tests collect before the client module exists.
    from src.llm_api_adapter.llms.anthropic_compatible.sync_client import (
        AnthropicCompatibleSyncClient,
    )

    endpoint = kwargs.pop("endpoint", ROOT)
    return AnthropicCompatibleSyncClient(
        api_key=KEY, endpoint=endpoint, transport=transport, **kwargs
    )


@pytest.fixture(autouse=True)
def _isolate_network_and_native_policy(monkeypatch):
    """Block non-mocked I/O and policy before the lazy client import."""
    import socket

    from src.llm_api_adapter.adapters import base_adapter
    from src.llm_api_adapter.llm_registry import llm_registry
    from src.llm_api_adapter.llms import request_rules
    from src.llm_api_adapter.llms.anthropic import sync_client as native_sync
    from src.llm_api_adapter.organization_registry import OrganizationPluginDiscovery

    attempts = []

    def forbidden(name):
        def fail(*args, **kwargs):
            attempts.append(name)
            raise AssertionError("forbidden network/discovery/native-policy path: " + name)

        return fail

    # requests_mock is the Requests send barrier: unmatched URLs cannot use the network.
    mocker = requests_mock.Mocker(real_http=False)
    mocker.start()
    closed_responses = []
    real_response_close = requests.Response.close

    def record_close(response):
        closed_responses.append(response)
        return real_response_close(response)

    monkeypatch.setattr(socket, "getaddrinfo", forbidden("DNS"))
    monkeypatch.setattr(httpx, "Client", forbidden("HTTPX sync factory"))
    monkeypatch.setattr(httpx, "AsyncClient", forbidden("HTTPX async factory"))
    monkeypatch.setattr(requests.Response, "close", record_close)
    monkeypatch.setattr(OrganizationPluginDiscovery, "discover", forbidden("plugin discovery"))
    for name in ("model_spec_for", "model_api_variant", "apply_model_request_rules", "resolve_model_spec"):
        monkeypatch.setattr(request_rules, name, forbidden("request_rules." + name))
    monkeypatch.setattr(llm_registry, "resolve_model_spec", forbidden("registry.resolve_model_spec"))
    monkeypatch.setattr(base_adapter, "resolve_model_spec", forbidden("base_adapter.resolve_model_spec"))
    monkeypatch.setattr(native_sync, "apply_model_request_rules", forbidden("native Claude rules"))
    try:
        yield {"requests": mocker, "attempts": attempts, "closed_responses": closed_responses}
    finally:
        mocker.stop()


def _install_sync_httpx(monkeypatch, handler):
    clients = []

    def make_client(**kwargs):
        kwargs.update(transport=httpx.MockTransport(handler), trust_env=False)
        client = REAL_HTTPX_CLIENT(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "Client", make_client)
    return clients


class _RequestsResponse:
    def __init__(self, *, lines=()):
        self.lines = list(lines)
        self.close = Mock()

    def iter_lines(self, decode_unicode=True):
        return iter(self.lines)

    def raise_for_status(self):
        return None


def _capture_requests(monkeypatch, *, lines=()):
    seen = []
    response = _RequestsResponse(lines=lines)

    def post(url, **kwargs):
        prepared = requests.Request(
            "POST", url, headers=kwargs.get("headers"), json=kwargs.get("json")
        ).prepare()
        seen.append((prepared, kwargs))
        return response

    monkeypatch.setattr("src.llm_api_adapter.llms.requests_transport.requests.post", post)
    return seen, response


def _assert_wire(request, *, model=MODEL, messages=MESSAGES, stream=False, expected_timeout=_UNSET):
    assert request.method == "POST"
    assert str(request.url) == MESSAGE_URL
    headers = {key.lower(): value for key, value in request.headers.items()}
    assert headers["x-api-key"] == KEY
    assert headers["content-type"] == "application/json"
    assert headers["anthropic-version"] == "2023-06-01"
    raw_body = request.content if isinstance(request, httpx.Request) else request.body
    body = json.loads(raw_body)
    expected = {"model": model, "messages": messages, "max_tokens": 37}
    if stream:
        expected["stream"] = True
    assert body == expected
    if isinstance(request, httpx.Request):
        assert request.extensions["timeout"]["read"] == 6.5
    else:
        assert request.stream is stream
        if expected_timeout is not _UNSET:
            assert request.timeout == expected_timeout


def _assert_requests_history(mock, *, model=MODEL, messages=MESSAGES, stream=False, expected_timeout=None):
    assert mock.call_count == 1
    _assert_wire(
        mock.request_history[0], model=model, messages=messages, stream=stream,
        expected_timeout=expected_timeout,
    )


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_json_uses_selected_transport_and_preserves_raw_messages_request(transport, monkeypatch, _isolate_network_and_native_policy):
    body = messages_response(model=MODEL, custom_future_field={"kept": True})
    original_messages = json.loads(json.dumps(MESSAGES))
    caller_messages = json.loads(json.dumps(MESSAGES))
    if transport == "requests":
        requests_http = _isolate_network_and_native_policy["requests"]
        requests_http.post(MESSAGE_URL, json=body)
        result = _client(transport).chat_completion(
            MODEL, timeout_s=6.5, messages=caller_messages, max_tokens=37
        )
        assert requests_http.call_count == 1
        _assert_wire(requests_http.request_history[0], model=MODEL, messages=original_messages, expected_timeout=6.5)
        assert len(_isolate_network_and_native_policy["closed_responses"]) == 1
    else:
        seen, sources = [], []

        class JsonSource(httpx.SyncByteStream):
            def __iter__(self):
                yield json.dumps(body).encode()

            def close(self):
                sources.append("closed")

        def handler(request):
            seen.append(request)
            return httpx.Response(200, stream=JsonSource(), request=request)

        clients = _install_sync_httpx(monkeypatch, handler)
        result = _client(transport).chat_completion(
            MODEL, timeout_s=6.5, messages=caller_messages, max_tokens=37
        )
        assert len(seen) == 1
        _assert_wire(seen[0], model=MODEL, messages=original_messages)
        assert sources == ["closed"]
        assert clients[0].is_closed
    assert caller_messages == original_messages
    assert _isolate_network_and_native_policy["attempts"] == []
    assert result == body
    assert result["custom_future_field"] == {"kept": True}


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_sse_returns_raw_ordered_events_and_closes_owned_response(transport, monkeypatch, _isolate_network_and_native_policy):
    lines = [
        'event: content_block_delta',
        'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"raw"}}',
        "",
        'event: future_event',
        'data: {"type":"future_event","opaque":7}',
        "",
        'data: [DONE]',
        "",
    ]
    caller_messages = json.loads(json.dumps(MESSAGES))
    original_messages = json.loads(json.dumps(MESSAGES))
    client = _client(transport)
    if transport == "requests":
        requests_http = _isolate_network_and_native_policy["requests"]
        requests_http.post(MESSAGE_URL, content="\n".join(lines).encode())
        stream = client.stream(
            MODEL, timeout_s=6.5, messages=caller_messages, max_tokens=37
        )
        assert requests_http.call_count == 0
        client.api_key = "changed-compatible-key"
        events = list(stream)
        assert requests_http.call_count == 1
        _assert_wire(requests_http.request_history[0], model=MODEL, messages=original_messages, stream=True, expected_timeout=6.5)
        assert len(_isolate_network_and_native_policy["closed_responses"]) == 1
    else:
        seen, clients, streams = [], [], []

        class Source(httpx.SyncByteStream):
            def __iter__(self):
                yield "\n".join(lines).encode()

            def close(self):
                streams.append("closed")

        def handler(request):
            seen.append(request)
            return httpx.Response(200, stream=Source(), request=request)

        clients = _install_sync_httpx(monkeypatch, handler)
        stream = client.stream(
            MODEL, timeout_s=6.5, messages=caller_messages, max_tokens=37
        )
        assert seen == []
        client.api_key = "changed-compatible-key"
        events = list(stream)
        assert len(seen) == 1
        _assert_wire(seen[0], model=MODEL, messages=original_messages, stream=True)
        assert streams == ["closed"]
        assert clients[0].is_closed
    assert caller_messages == original_messages
    assert events == [
        SSEEvent("content_block_delta", {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "raw"}}),
        SSEEvent("future_event", {"type": "future_event", "opaque": 7}),
    ]
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "status,error_type,error_class",
    [
        (401, "authentication_error", LLMAPIAuthorizationError),
        (429, "rate_limit_error", LLMAPIRateLimitError),
        (400, "invalid_request_error", LLMAPIClientError),
        (503, "overloaded_error", LLMAPIServerError),
        (504, "api_error", LLMAPITimeoutError),
    ],
)
def test_http_failures_map_to_public_categories_without_retry(status, error_type, error_class, _isolate_network_and_native_policy):
    requests_http = _isolate_network_and_native_policy["requests"]
    requests_http.post(
        MESSAGE_URL, status_code=status,
        json={"error": {"type": error_type, "message": "controlled"}},
    )
    with pytest.raises(error_class):
        _client().chat_completion(MODEL, messages=MESSAGES, max_tokens=37)
    _assert_requests_history(requests_http)
    assert len(_isolate_network_and_native_policy["closed_responses"]) == 1
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
def test_known_messages_sse_errors_and_malformed_json_keep_public_errors(_isolate_network_and_native_policy):
    requests_http = _isolate_network_and_native_policy["requests"]
    for error_type, error_class in (
        ("authentication_error", LLMAPIAuthorizationError),
        ("rate_limit_error", LLMAPIRateLimitError),
        ("api_error", LLMAPIServerError),
        ("overloaded_error", LLMAPIServerError),
    ):
        lines = ["event: error", "data: " + json.dumps({"type": "error", "error": {"type": error_type, "message": "controlled"}}), ""]
        requests_http.post(MESSAGE_URL, content="\n".join(lines).encode())
        with pytest.raises(error_class):
            list(_client().stream(MODEL, messages=MESSAGES, max_tokens=37))
        _assert_requests_history(requests_http, stream=True)
        assert len(_isolate_network_and_native_policy["closed_responses"]) == 1
        _isolate_network_and_native_policy["closed_responses"].clear()
        requests_http.reset()

    requests_http.post(MESSAGE_URL, content=b"data: {bad json\n\n")
    with pytest.raises(LLMAPIClientError):
        list(_client().stream(MODEL, messages=MESSAGES, max_tokens=37))
    _assert_requests_history(requests_http, stream=True)
    assert len(_isolate_network_and_native_policy["closed_responses"]) == 1
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
def test_provider_diagnostics_keep_code_and_type_independent_and_sse_uses_type_first():
    from types import SimpleNamespace
    from src.llm_api_adapter.errors.llm_api_error import ProviderError
    from src.llm_api_adapter.llms.transports import SSEEvent

    client = _client()
    response = SimpleNamespace(
        status_code=400,
        json=lambda: {"error": {"code": "unknown_code", "type": "rate_limit_error", "message": "safe"}},
    )
    with pytest.raises(LLMAPIClientError) as caught:
        client._handle_http_error(SimpleNamespace(response=response))
    assert caught.value.provider_error == ProviderError(
        http_status=400, code="unknown_code", error_type="rate_limit_error"
    )

    with pytest.raises(LLMAPIRateLimitError) as caught:
        client._handle_http_error(SimpleNamespace(response=SimpleNamespace(
            status_code=429,
            json=lambda: {"error": {"code": "rate_limit_error", "type": "", "message": ""}},
        )))
    assert caught.value.detail == "rate_limit_error"
    assert caught.value.provider_error.error_type is None

    with pytest.raises(LLMAPIRateLimitError) as caught:
        client._handle_stream_error(SSEEvent("error", {
            "error": {"code": "authentication_error", "type": "rate_limit_error", "message": "event"}
        }))
    assert caught.value.provider_error == ProviderError(
        code="authentication_error", error_type="rate_limit_error"
    )

    with pytest.raises(LLMAPIClientError) as caught:
        client._handle_stream_error(SSEEvent("error", {
            "type": "error", "code": "rate_limit_error", "message": ""
        }))
    assert caught.value.detail == "error"
    assert caught.value.provider_error.error_type is None


@pytest.mark.unit
def test_request_handler_uses_prepared_case_insensitive_key_after_rotation():
    from src.llm_api_adapter.errors.llm_api_error import ProviderError
    from src.llm_api_adapter.llms.transports import TransportRequest

    client = _client()
    request = TransportRequest(
        MESSAGE_URL, {"X-API-KEY": "prepared-secret", "content-type": "application/json"}, {}
    )
    client.api_key = "rotated-secret"
    with pytest.raises(LLMAPIClientError) as caught:
        client._call_with_request_key(
            request,
            client._handle_stream_error,
            SSEEvent("error", {"error": {
                "code": "prepared-secret", "type": "unknown-safe-type", "message": "event"
            }}),
        )
    assert caught.value.provider_error == ProviderError(
        code=None, error_type="unknown-safe-type"
    )


@pytest.mark.unit
def test_keyless_mixin_filters_credential_url_and_custom_formatter_diagnostics():
    from src.llm_api_adapter.errors.llm_api_error import ProviderError
    from src.llm_api_adapter.llms.anthropic_compatible.sync_client import _SyncMessagesExecutionMixin
    from src.llm_api_adapter.llms.transports import SSEEvent

    bridge = object.__new__(_SyncMessagesExecutionMixin)
    with pytest.raises(LLMAPIClientError) as caught:
        bridge._handle_stream_error(SSEEvent("error", {
            "error": {
                "type": "https://u:p@fixture.invalid/a",
                "code": 0,
                "message": "normal",
            }
        }))
    assert caught.value.provider_error == ProviderError(code=0, error_type=None)

    bridge._format_diagnostic = lambda value: value.replace("private", "")
    with pytest.raises(LLMAPIClientError) as caught:
        bridge._handle_stream_error(SSEEvent("error", {
            "error": {"type": "future", "code": "private-code", "message": "normal"}
        }))
    assert caught.value.provider_error == ProviderError(code=None, error_type="future")


@pytest.mark.unit
def test_execution_error_clone_uses_prepared_key_for_provider_metadata():
    from src.llm_api_adapter.errors.llm_api_error import ProviderError

    client = _client()
    client.api_key = "configured-key"
    client._headers = lambda: {"X-API-Key": "sent/fixture", "Content-Type": "application/json"}
    original = LLMAPIClientError(
        detail="ordinary",
        provider_error=ProviderError(
            http_status=422, code="sent%2ffixture", error_type="future"
        ),
    )

    class Transport:
        def post_json(self, request, **kwargs):
            raise original

    client._sync_transport = Transport()
    with pytest.raises(LLMAPIClientError) as caught:
        client.chat_completion(MODEL, messages=MESSAGES, max_tokens=37)
    assert caught.value is not original
    assert caught.value.provider_error.http_status == 422
    assert caught.value.provider_error.code is None
    assert caught.value.provider_error.error_type == "future"


@pytest.mark.unit
@pytest.mark.parametrize(
    "endpoint",
    ["", "ftp://gateway.example", "https://user:pass@gateway.example/v1", "https://gateway.example/v1?x=1", "https://gateway.example/v1#fragment", "https://gateway.example/v1/messages"],
)
def test_invalid_explicit_roots_fail_before_transport(endpoint, monkeypatch, _isolate_network_and_native_policy):
    from src.llm_api_adapter.llms.requests_transport import RequestsSyncTransport

    send = Mock(side_effect=AssertionError("invalid root reached provider I/O"))
    monkeypatch.setattr(RequestsSyncTransport, "post_json", send)
    with pytest.raises(LLMConfigError):
        _client(endpoint=endpoint)
    send.assert_not_called()
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
def test_root_is_required(_isolate_network_and_native_policy):
    from src.llm_api_adapter.llms.anthropic_compatible.sync_client import AnthropicCompatibleSyncClient

    with pytest.raises((TypeError, LLMConfigError)):
        AnthropicCompatibleSyncClient(api_key=KEY)
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_early_consumer_close_releases_owned_source_and_client(transport, monkeypatch, _isolate_network_and_native_policy):
    lines = ['data: {"type":"future_event","value":1}', "", 'data: {"type":"future_event","value":2}', ""]
    if transport == "requests":
        seen, response = _capture_requests(monkeypatch, lines=lines)
        stream = _client(transport).stream(MODEL, messages=json.loads(json.dumps(MESSAGES)), max_tokens=37)
        next(stream)
        stream.close()
        assert len(seen) == 1
        assert response.close.call_count == 1
    else:
        sources, seen = [], []

        class Source(httpx.SyncByteStream):
            def __iter__(self):
                yield "\n".join(lines).encode()

            def close(self):
                sources.append("closed")

        def handler(request):
            seen.append(request)
            return httpx.Response(200, stream=Source(), request=request)

        clients = _install_sync_httpx(monkeypatch, handler)
        stream = _client(transport).stream(MODEL, messages=json.loads(json.dumps(MESSAGES)), max_tokens=37)
        next(stream)
        stream.close()
        assert len(seen) == 1
        assert sources == ["closed"]
        assert clients[0].is_closed
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
def test_httpx_malformed_stream_closes_source_and_client(monkeypatch, _isolate_network_and_native_policy):
    sources, seen = [], []

    class Source(httpx.SyncByteStream):
        def __iter__(self):
            yield b"data: {broken json\n\n"

        def close(self):
            sources.append("closed")

    def handler(request):
        seen.append(request)
        return httpx.Response(200, stream=Source(), request=request)

    clients = _install_sync_httpx(monkeypatch, handler)
    with pytest.raises(LLMAPIClientError):
        list(_client("httpx").stream(MODEL, messages=json.loads(json.dumps(MESSAGES)), max_tokens=37))
    assert len(seen) == 1
    assert sources == ["closed"]
    assert clients[0].is_closed
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "transport,error,error_class",
    [
        ("requests", requests.Timeout("controlled"), LLMAPITimeoutError),
        ("requests", requests.ConnectionError("controlled"), LLMAPIClientError),
        ("httpx", httpx.ReadTimeout("controlled"), LLMAPITimeoutError),
        ("httpx", httpx.ConnectError("controlled"), LLMAPIClientError),
    ],
)
def test_selected_transport_failures_map_once_without_fallback(transport, error, error_class, monkeypatch, _isolate_network_and_native_policy):
    caller_messages = json.loads(json.dumps(MESSAGES))
    original_messages = json.loads(json.dumps(MESSAGES))
    if transport == "requests":
        requests_http = _isolate_network_and_native_policy["requests"]
        requests_http.post(MESSAGE_URL, exc=error)
        with pytest.raises(error_class):
            _client(transport).chat_completion(MODEL, timeout_s=6.5, messages=caller_messages, max_tokens=37)
        _assert_requests_history(
            requests_http, model=MODEL, messages=original_messages,
            expected_timeout=6.5,
        )
    else:
        seen = []

        def handler(request):
            seen.append(request)
            raise type(error)("controlled", request=request)

        clients = _install_sync_httpx(monkeypatch, handler)
        with pytest.raises(error_class):
            _client(transport).chat_completion(MODEL, timeout_s=6.5, messages=caller_messages, max_tokens=37)
        assert len(seen) == 1
        assert clients[0].is_closed
        request = seen[0]
        _assert_wire(request, model=MODEL, messages=original_messages)
    assert caller_messages == original_messages
    assert _isolate_network_and_native_policy["attempts"] == []


@pytest.mark.unit
def test_prepared_sync_execution_is_independent_of_generic_instance_state():
    from src.llm_api_adapter.llms.anthropic_compatible.sync_client import _SyncMessagesExecutionMixin
    from src.llm_api_adapter.llms.transports import JSONResponse, TransportRequest

    class ControlledTransport:
        def __init__(self):
            self.requests = []
            self.source = None
            self.callbacks = []

        def post_json(self, request, **kwargs):
            self.requests.append(request)
            self.callbacks.append(kwargs)
            return JSONResponse({"url": request.url})

        def post_sse(self, request, **kwargs):
            self.requests.append(request)
            self.callbacks.append(kwargs)

            class Source:
                def __init__(self):
                    self.closed = 0
                    self.items = iter([SSEEvent("future", {"opaque": True})])

                def __iter__(self):
                    return self

                def __next__(self):
                    return next(self.items)

                def close(self):
                    self.closed += 1

            self.source = Source()
            return self.source

    bridge = object.__new__(_SyncMessagesExecutionMixin)
    transport = ControlledTransport()
    bridge._get_sync_transport = lambda: transport
    first = TransportRequest("https://one.example/prefix/messages", {"x-api-key": "one"}, {"model": "m1"})
    second = TransportRequest("http://two.example/root/messages", {"x-workspace": "two"}, {"model": "m2"})

    assert bridge._execute_prepared_request(first).json() == {"url": first.url}
    assert bridge._execute_prepared_request(second).json() == {"url": second.url}
    events = bridge._execute_prepared_stream(second)
    assert next(events) == SSEEvent("future", {"opaque": True})
    events.close()

    assert [request.url for request in transport.requests] == [first.url, second.url, second.url]
    assert transport.requests[0].headers_dict() == {"x-api-key": "one"}
    assert transport.requests[1].headers_dict() == {"x-workspace": "two"}
    assert transport.source.closed == 1
    assert transport.callbacks[0]["http_error_handler"].__self__ is bridge
    assert transport.callbacks[1]["http_error_handler"].__self__ is bridge
    assert transport.callbacks[2]["http_error_handler"].__self__ is bridge
    assert transport.callbacks[2]["stream_error_handler"].__self__ is bridge
    assert not hasattr(bridge, "api_key")
    assert not hasattr(bridge, "endpoint")


@pytest.mark.unit
def test_compatible_diagnostics_redact_keys_and_credential_urls():
    client = _client()
    diagnostic = client._format_diagnostic(
        f"key={KEY}; request=https://name:secret@gateway.example/path?token=private#fragment"
    )
    representation = repr(client)

    assert KEY not in diagnostic
    assert "name:secret" not in diagnostic
    assert "token=private" not in diagnostic
    assert "#fragment" not in diagnostic
    assert KEY not in representation


@pytest.mark.unit
def test_sync_repr_redacts_ordinary_key_encoded_in_valid_endpoint_path():
    from urllib.parse import quote

    from src.llm_api_adapter.llms.anthropic_compatible.sync_client import AnthropicCompatibleSyncClient

    endpoint = f"https://gateway.example/prefix/{quote(KEY, safe='')}"
    client = AnthropicCompatibleSyncClient(api_key=KEY, endpoint=endpoint)
    representation = repr(client)

    assert client.api_key == KEY
    assert client.endpoint == endpoint
    assert KEY not in representation
    assert quote(KEY, safe="") not in representation


@pytest.mark.unit
def test_sync_configuration_preserves_whitespace_and_builds_headers_once_per_operation():
    from src.llm_api_adapter.llms.anthropic_compatible.sync_client import AnthropicCompatibleSyncClient
    from src.llm_api_adapter.llms.transports import JSONResponse

    client = AnthropicCompatibleSyncClient(api_key=" ", endpoint=ROOT)
    calls, captured = [], []

    def headers():
        calls.append(len(calls) + 1)
        return {"x-call": str(calls[-1])}

    class Transport:
        def post_json(self, request, **kwargs):
            captured.append(request)
            return JSONResponse({"ok": True})

        def post_sse(self, request, **kwargs):
            captured.append(request)

            class Source:
                def __init__(self):
                    self.done = False
                    self.closed = 0

                def __iter__(self):
                    return self

                def __next__(self):
                    if self.done:
                        raise StopIteration
                    self.done = True
                    return SSEEvent("future", {})

                def close(self):
                    self.closed += 1

            self.source = Source()
            return self.source

    client._headers = headers
    client._sync_transport = Transport()
    assert client.chat_completion(" ", max_tokens=1) == {"ok": True}
    assert list(client.stream(" ", max_tokens=1)) == [SSEEvent("future", {})]

    assert calls == [1, 2]
    assert [request.headers_dict() for request in captured] == [{"x-call": "1"}, {"x-call": "2"}]
    assert [request.payload["model"] for request in captured] == [" ", " "]
    assert client.api_key == " "


@pytest.mark.unit
def test_direct_sync_stream_freezes_nested_payload_at_call_time():
    from src.llm_api_adapter.llms.transports import SSEEvent

    client = _client()
    captured = []

    class Transport:
        def post_sse(self, request, **kwargs):
            captured.append(request)
            return iter([SSEEvent("future", {})])

    client._sync_transport = Transport()
    payload = {"messages": [{"content": {"text": "before"}}]}
    stream = client.stream(MODEL, **payload)
    payload["messages"][0]["content"]["text"] = "after"

    assert list(stream) == [SSEEvent("future", {})]
    assert captured[0].payload["messages"][0]["content"]["text"] == "before"


@pytest.mark.unit
def test_generic_execution_sanitizes_both_error_fields_without_mutating_original():
    from urllib.parse import quote

    from src.llm_api_adapter.errors.llm_api_error import LLMAPIClientError

    client = _client()
    encoded_key = quote(KEY, safe="")
    original = LLMAPIClientError(
        message=f"failed {KEY} {encoded_key} https://user:pass@gateway.example/?token=x",
        detail=f"detail {KEY} {encoded_key} https://user:pass@gateway.example/#fragment",
    )

    class Transport:
        def post_json(self, request, **kwargs):
            raise original

    client._sync_transport = Transport()
    with pytest.raises(LLMAPIClientError) as raised:
        client.chat_completion(MODEL, messages=MESSAGES)

    assert raised.value is not original
    assert original.message.startswith("failed " + KEY)
    assert original.detail.startswith("detail " + KEY)
    for visible in (str(raised.value), raised.value.message, raised.value.detail or "", repr(raised.value)):
        assert KEY not in visible
        assert encoded_key not in visible
        assert "user:pass" not in visible
        assert "token=x" not in visible
        assert "#fragment" not in visible


@pytest.mark.unit
def test_sync_stream_handles_eager_and_cleanup_core_errors_safely():
    from src.llm_api_adapter.errors.llm_api_error import LLMAPIClientError

    client = _client()
    eager = LLMAPIClientError(message=f"source {KEY}", detail=f"{KEY} https://user:pass@host/?x=1")

    class EagerTransport:
        def post_sse(self, request, **kwargs):
            raise eager

    client._sync_transport = EagerTransport()
    with pytest.raises(LLMAPIClientError) as raised_eager:
        list(client.stream(MODEL, messages=MESSAGES))
    assert raised_eager.value is not eager
    assert KEY not in str(raised_eager.value)
    assert "user:pass" not in str(raised_eager.value)

    cleanup = LLMAPIClientError(message=f"cleanup {KEY}")

    class CleanupTransport:
        def post_sse(self, request, **kwargs):
            class Source:
                def __iter__(self):
                    return iter(())

                def close(self):
                    raise cleanup

            return Source()

    client._sync_transport = CleanupTransport()
    with pytest.raises(LLMAPIClientError) as raised_cleanup:
        list(client.stream(MODEL, messages=MESSAGES))
    assert raised_cleanup.value is not cleanup
    assert KEY not in str(raised_cleanup.value)


@pytest.mark.unit
def test_keyless_sync_bridge_preserves_error_identity_and_primary_close_failure():
    from src.llm_api_adapter.errors.llm_api_error import LLMAPIClientError
    from src.llm_api_adapter.llms.anthropic_compatible.sync_client import _SyncMessagesExecutionMixin
    from src.llm_api_adapter.llms.transports import TransportRequest

    bridge = object.__new__(_SyncMessagesExecutionMixin)
    native_error = LLMAPIClientError(detail="native")

    class EagerTransport:
        def post_sse(self, request, **kwargs):
            raise native_error

    bridge._get_sync_transport = lambda: EagerTransport()
    with pytest.raises(LLMAPIClientError) as raised:
        list(bridge._execute_prepared_stream(TransportRequest("https://one.example/messages")))
    assert raised.value is native_error

    decode_error = json.JSONDecodeError("bad JSON", "secret response", 0)

    class DecodeTransport:
        def post_json(self, request, **kwargs):
            raise decode_error

    bridge._get_sync_transport = lambda: DecodeTransport()
    with pytest.raises(json.JSONDecodeError) as decode_raised:
        bridge._execute_prepared_request(TransportRequest("https://one.example/messages"))
    assert decode_raised.value is decode_error
    assert not hasattr(bridge, "api_key")
    assert not hasattr(bridge, "endpoint")

    primary = RuntimeError("iteration")

    class BrokenSource:
        def __iter__(self):
            return self

        def __next__(self):
            raise primary

        def close(self):
            raise ValueError("secondary close")

    class IterationTransport:
        def post_sse(self, request, **kwargs):
            return BrokenSource()

    bridge._get_sync_transport = lambda: IterationTransport()
    events = bridge._execute_prepared_stream(TransportRequest("https://two.example/messages"))
    with pytest.raises(RuntimeError) as iter_error:
        list(events)
    assert iter_error.value is primary


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_success_status_malformed_json_maps_to_client_error_and_closes(transport, monkeypatch, _isolate_network_and_native_policy):
    if transport == "requests":
        mock = _isolate_network_and_native_policy["requests"]
        mock.post(MESSAGE_URL, text="not-json", status_code=200)
        with pytest.raises(LLMAPIClientError, match="Malformed JSON response"):
            _client("requests").chat_completion(MODEL, messages=MESSAGES, max_tokens=37)
        _assert_requests_history(mock)
        assert len(_isolate_network_and_native_policy["closed_responses"]) == 1
    else:
        seen = []

        def handler(request):
            seen.append(request)
            return httpx.Response(200, text="not-json", request=request)

        clients = _install_sync_httpx(monkeypatch, handler)
        with pytest.raises(LLMAPIClientError, match="Malformed JSON response"):
            _client("httpx").chat_completion(MODEL, messages=MESSAGES, max_tokens=37)
        assert len(seen) == 1
        assert clients[0].is_closed


@pytest.mark.unit
def test_shared_messages_diagnostic_helper_always_filters_request_keys():
    from src.llm_api_adapter.errors.llm_api_error import ProviderError
    from src.llm_api_adapter.llms.anthropic_compatible.errors import safe_messages_provider_error

    original = ProviderError(code="new%2fsecret-key", error_type="sent-secret")
    safe = safe_messages_provider_error(
        original,
        ("", "sent-secret", "new/secret-key"),
        lambda value: str(value),
    )
    assert safe.http_status is None
    assert safe.code is None
    assert safe.error_type is None
    assert original.code == "new%2fsecret-key"
    assert original.error_type == "sent-secret"

    adversarial = safe_messages_provider_error(
        ProviderError(error_type="redacted"),
        "redacted",
        lambda _value: "redacted",
    )
    assert adversarial.error_type is None

    reintroduction = safe_messages_provider_error(
        ProviderError(code="[redacted]"),
        ("redacted", "[[redacted]]"),
        lambda _value: "[redacted]",
    )
    assert reintroduction.code is None


