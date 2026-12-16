"""Native Mistral Responses lifecycle and diagnostic regression tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
import sys
from pathlib import Path
from typing import Any

import pytest
import requests


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src"), str(REPOSITORY_ROOT)):
    if source not in sys.path:
        sys.path.insert(0, source)

import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.llms.requests_transport as requests_transport_module
import llm_api_adapter_mistral.clients.async_client as mistral_async_client_module
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
)
from llm_api_adapter.llm_registry.llm_registry import RegistrySpec
from llm_api_adapter.llms.transports import (
    HTTPErrorHandler,
    JSONResponse,
    MultipartForm,
    SSEEvent,
    StreamErrorHandler,
    SyncTransport,
    TransportRequest,
)
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter_mistral.adapter import MistralAdapter
from llm_api_adapter_mistral.plugin import PLUGIN


MODEL = "mistral-large-4"
API_KEY = "mistral-lifecycle-secret-key"
QUERY_SECRET = "url-token-lifecycle-secret"
REASONING_MARKER = "synthetic-reasoning-marker"
TOOL_ARGUMENT_MARKER = "synthetic-tool-argument-marker"
DOCUMENT_MARKER = "synthetic-document-marker"
MESSAGE = [{"role": "user", "content": "Answer briefly."}]


@pytest.fixture
def mistral_registry(monkeypatch: pytest.MonkeyPatch) -> RegistrySpec:
    registry = RegistrySpec()
    assert PLUGIN.model_metadata is not None
    assert registry.register_organization_metadata(PLUGIN.model_metadata)
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", registry)
    return registry


def new_adapter() -> MistralAdapter:
    return MistralAdapter(api_key=API_KEY, model=MODEL, company="mistral")


def response_event(event_name: str, payload: Mapping[str, Any]) -> SSEEvent:
    return SSEEvent(event=event_name, data=dict(payload))


class ErrorResponse:
    """Minimal HTTP response that raises the configured requests exception."""

    status_code: int
    message: str

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message

    def json(self) -> dict[str, Any]:
        return {"error": {"type": "authentication_error", "message": self.message}}

    def raise_for_status(self) -> None:
        error = requests.HTTPError(self.message, response=self)
        raise error

    def close(self) -> None:
        return None


class FailingSSETransport(SyncTransport):
    """Pass a provider error through the real native callback boundary."""

    event: SSEEvent
    closed: bool

    def __init__(self, event: SSEEvent) -> None:
        self.event = event
        self.closed = False

    def post_json(
        self, request: TransportRequest, *, http_error_handler: HTTPErrorHandler | None = None
    ) -> JSONResponse:
        raise AssertionError("lifecycle stream tests do not submit JSON")

    def post_multipart(
        self,
        request: TransportRequest,
        form: MultipartForm,
        *,
        http_error_handler: HTTPErrorHandler | None = None,
    ) -> JSONResponse:
        raise AssertionError("lifecycle stream tests do not submit multipart")

    def post_sse(
        self,
        request: TransportRequest,
        *,
        http_error_handler: HTTPErrorHandler | None = None,
        stream_error_handler: StreamErrorHandler | None = None,
    ) -> Iterator[SSEEvent]:
        def events() -> Iterator[SSEEvent]:
            try:
                yield response_event("response.output_text.delta", {"delta": "partial"})
                if self.event.event != "response.failed":
                    assert stream_error_handler is not None
                    stream_error_handler(self.event)
                yield self.event
            finally:
                self.closed = True

        return events()


@pytest.mark.integration
@pytest.mark.parametrize("method", ["stream_chat", "astream_chat"])
def test_stream_setup_order_and_source_close(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    adapter = new_adapter()
    calls: list[str] = []
    endpoints: list[str] = []
    closed: list[str] = []
    expected_url = "https://mistral.example.test/responses"

    def sync_source() -> Iterator[SSEEvent]:
        try:
            yield response_event("response.output_text.delta", {"delta": "x"})
            yield response_event("response.output_text.delta", {"delta": "pending"})
        finally:
            closed.append("closed")

    async def async_source() -> AsyncIterator[SSEEvent]:
        try:
            yield response_event("response.output_text.delta", {"delta": "x"})
            yield response_event("response.output_text.delta", {"delta": "pending"})
        finally:
            closed.append("closed")

    source = sync_source() if method == "stream_chat" else async_source()
    retained_sources = [source]

    class RecordingClient:
        def _generate_stream(self, request: Mapping[str, Any]) -> Any:
            calls.append("generate")
            endpoints.append(request["kwargs"]["endpoint"])
            return retained_sources[0]

    def create_client() -> RecordingClient:
        calls.append("factory")
        adapter.endpoint = expected_url
        return RecordingClient()

    build_params = adapter._build_stream_params

    def recording_build_params(**kwargs: Any) -> dict[str, Any]:
        calls.append("build")
        return build_params(**kwargs)

    monkeypatch.setattr(adapter, "_create_sync_client", create_client)
    monkeypatch.setattr(adapter, "_create_async_client", create_client)
    monkeypatch.setattr(adapter, "_build_stream_params", recording_build_params)

    if method == "stream_chat":
        stream = adapter.stream_chat(MESSAGE, buffer_chars=1)
        assert next(stream) == "x"
        stream.close()
        assert closed == ["closed"]
    else:
        async def consume_one_and_close() -> None:
            stream = adapter.astream_chat(MESSAGE, buffer_chars=1)
            assert await anext(stream) == "x"
            await stream.aclose()
            assert closed == ["closed"]

        asyncio.run(consume_one_and_close())

    assert calls == ["factory", "build", "generate"]
    assert endpoints == [expected_url]


@pytest.mark.integration
@pytest.mark.parametrize("method", ["stream_chat", "astream_chat"])
def test_native_stream_eof_without_terminal_never_completes_or_flushes(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    adapter = new_adapter()
    visible: list[str] = []
    completed: list[ChatResponse] = []
    pending = response_event("response.output_text.delta", {"delta": "ABCDE"})

    if method == "stream_chat":
        transport = FailingSSETransport(SSEEvent(event=None, data={}))

        def source(
            request: TransportRequest,
            *,
            http_error_handler: HTTPErrorHandler | None = None,
            stream_error_handler: StreamErrorHandler | None = None,
        ) -> Iterator[SSEEvent]:
            try:
                yield pending
            finally:
                transport.closed = True

        monkeypatch.setattr(transport, "post_sse", source)
        adapter._sync_transport = transport
        with pytest.raises(LLMAPIClientError):
            list(adapter.stream_chat(MESSAGE, buffer_chars=3, on_chunk=lambda chunk: visible.append(chunk.text), on_done=completed.append))
        assert visible == ["ABC"]
        assert transport.closed
    else:
        closed: list[bool] = []

        def stream_request(
            url: str,
            *,
            headers: Mapping[str, str] | None = None,
            payload: Any = None,
            timeout: float | None = None,
            http_error_handler: HTTPErrorHandler | None = None,
            stream_error_handler: StreamErrorHandler | None = None,
        ) -> AsyncIterator[SSEEvent]:
            async def events() -> AsyncIterator[SSEEvent]:
                try:
                    yield pending
                finally:
                    closed.append(True)

            return events()

        monkeypatch.setattr(mistral_async_client_module, "async_stream_request", stream_request)

        async def collect() -> None:
            with pytest.raises(LLMAPIClientError):
                async for _ in adapter.astream_chat(
                    MESSAGE,
                    buffer_chars=3,
                    on_chunk=lambda chunk: visible.append(chunk.text),
                    on_done=completed.append,
                ):
                    pass

        asyncio.run(collect())
        assert visible == ["ABC"]
        assert closed == [True]

    assert completed == []


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
def test_sync_http_diagnostics_redact_native_credentials(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    streaming: bool,
) -> None:
    adapter = new_adapter()
    message = f"{API_KEY} https://example.invalid/fail?token={QUERY_SECRET}"
    response = ErrorResponse(403, message)
    calls: list[str] = []

    def post(url: str, **kwargs: Any) -> ErrorResponse:
        calls.append(url)
        response.message = message
        return response

    monkeypatch.setattr(requests_transport_module.requests, "post", post)
    with pytest.raises(LLMAPIAuthorizationError) as caught:
        if streaming:
            list(adapter.stream_chat(MESSAGE))
        else:
            adapter.chat(MESSAGE)

    assert len(calls) == 1
    assert API_KEY not in caplog.text
    assert QUERY_SECRET not in caplog.text
    assert API_KEY not in str(caught.value)
    assert QUERY_SECRET not in str(caught.value)
    assert "[redacted URL]" in caplog.text


@pytest.mark.integration
def test_sync_failed_stream_maps_category_and_redacts_provider_detail(
    mistral_registry: RegistrySpec,
) -> None:
    adapter = new_adapter()
    detail = f"{API_KEY} https://example.invalid/fail?token={QUERY_SECRET}"
    provider_error = response_event(
        "response.failed",
        {"response": {"error": {"type": "rate_limit_error", "message": detail}}},
    )
    transport = FailingSSETransport(provider_error)
    adapter._sync_transport = transport
    completed: list[ChatResponse] = []

    with pytest.raises(LLMAPIRateLimitError) as caught:
        list(adapter.stream_chat(MESSAGE, on_done=completed.append))

    assert completed == []
    assert transport.closed
    assert API_KEY not in str(caught.value)
    assert QUERY_SECRET not in str(caught.value)


@pytest.mark.integration
def test_async_failed_stream_maps_category_and_redacts_provider_detail(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = new_adapter()
    detail = f"{API_KEY} https://example.invalid/fail?token={QUERY_SECRET}"
    provider_error = response_event(
        "response.failed",
        {"response": {"error": {"type": "rate_limit_error", "message": detail}}},
    )
    closed: list[bool] = []

    def stream_request(
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        payload: Any = None,
        timeout: float | None = None,
        http_error_handler: HTTPErrorHandler | None = None,
        stream_error_handler: StreamErrorHandler | None = None,
    ) -> AsyncIterator[SSEEvent]:
        async def events() -> AsyncIterator[SSEEvent]:
            try:
                yield response_event(
                    "response.output_text.delta", {"delta": "pending text"}
                )
                yield provider_error
            finally:
                closed.append(True)

        return events()

    monkeypatch.setattr(mistral_async_client_module, "async_stream_request", stream_request)

    async def collect() -> None:
        with pytest.raises(LLMAPIRateLimitError) as caught:
            async for _ in adapter.astream_chat(MESSAGE):
                pass
        assert API_KEY not in str(caught.value)
        assert QUERY_SECRET not in str(caught.value)

    asyncio.run(collect())
    assert closed == [True]


@pytest.mark.integration
@pytest.mark.parametrize("method", ["stream_chat", "astream_chat"])
@pytest.mark.parametrize(
    "message",
    [
        None,
        {
            "reasoning": REASONING_MARKER,
            "tool_arguments": TOOL_ARGUMENT_MARKER,
            "document": DOCUMENT_MARKER,
        },
    ],
)
def test_response_failed_without_scalar_message_does_not_render_raw_event(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    method: str,
    message: object,
) -> None:
    adapter = new_adapter()
    error_data: dict[str, Any] = {"type": "rate_limit_error"}
    if message is not None:
        error_data["message"] = message
    provider_error = response_event(
        "response.failed",
        {"response": {"error": error_data, "output": []}},
    )
    completed: list[ChatResponse] = []
    error_text = ""
    chunks: list[str] = []

    if method == "stream_chat":
        transport = FailingSSETransport(provider_error)
        adapter._sync_transport = transport
        with pytest.raises(LLMAPIRateLimitError) as caught:
            list(
                adapter.stream_chat(
                    MESSAGE,
                    buffer_chars=100,
                    on_chunk=lambda chunk: chunks.append(chunk.text),
                    on_done=completed.append,
                )
            )
        assert transport.closed
        error_text = str(caught.value)
    else:
        closed: list[bool] = []

        def stream_request(
            url: str,
            *,
            headers: Mapping[str, str] | None = None,
            payload: Any = None,
            timeout: float | None = None,
            http_error_handler: HTTPErrorHandler | None = None,
            stream_error_handler: StreamErrorHandler | None = None,
        ) -> AsyncIterator[SSEEvent]:
            async def events() -> AsyncIterator[SSEEvent]:
                try:
                    yield response_event(
                        "response.output_text.delta", {"delta": "pending text"}
                    )
                    yield provider_error
                finally:
                    closed.append(True)

            return events()

        monkeypatch.setattr(mistral_async_client_module, "async_stream_request", stream_request)

        async def collect() -> None:
            nonlocal error_text
            with pytest.raises(LLMAPIRateLimitError) as async_caught:
                async for _ in adapter.astream_chat(
                    MESSAGE,
                    buffer_chars=100,
                    on_chunk=lambda chunk: chunks.append(chunk.text),
                    on_done=completed.append,
                ):
                    pass
            error_text = str(async_caught.value)

        asyncio.run(collect())
        assert closed == [True]

    assert completed == []
    assert chunks == []
    assert API_KEY not in error_text
    assert QUERY_SECRET not in error_text
    assert REASONING_MARKER not in error_text
    assert TOOL_ARGUMENT_MARKER not in error_text
    assert DOCUMENT_MARKER not in error_text
    assert API_KEY not in caplog.text
    assert QUERY_SECRET not in caplog.text
    assert REASONING_MARKER not in caplog.text
    assert TOOL_ARGUMENT_MARKER not in caplog.text
    assert DOCUMENT_MARKER not in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
def test_async_http_diagnostics_redact_native_credentials(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    streaming: bool,
) -> None:
    import httpx

    adapter = new_adapter()
    message = f"{API_KEY} https://example.invalid/fail?token={QUERY_SECRET}"

    class AsyncErrorResponse:
        status_code = 403
        request: httpx.Request

        def __init__(self, url: str) -> None:
            self.request = httpx.Request("POST", url)

        def raise_for_status(self) -> None:
            response = httpx.Response(403, request=self.request)
            raise httpx.HTTPStatusError(message, request=self.request, response=response)

        def json(self) -> dict[str, Any]:
            return {"error": {"type": "authentication_error", "message": message}}

        async def aread(self) -> None:
            return None

        async def aclose(self) -> None:
            return None

        async def aiter_lines(self) -> AsyncIterator[str]:
            if False:
                yield ""

    class AsyncErrorClient:
        async def post(self, url: str, **kwargs: Any) -> AsyncErrorResponse:
            return AsyncErrorResponse(url)

        def build_request(self, method: str, url: str, **kwargs: Any) -> httpx.Request:
            return httpx.Request(method, url)

        async def send(self, request: httpx.Request, *, stream: bool) -> AsyncErrorResponse:
            return AsyncErrorResponse(str(request.url))

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(httpx, "AsyncClient", AsyncErrorClient)

    async def call() -> None:
        with pytest.raises(LLMAPIAuthorizationError) as caught:
            if streaming:
                async for _ in adapter.astream_chat(MESSAGE):
                    pass
            else:
                await adapter.achat(MESSAGE)
        assert API_KEY not in str(caught.value)
        assert QUERY_SECRET not in str(caught.value)

    asyncio.run(call())
    assert API_KEY not in caplog.text
    assert QUERY_SECRET not in caplog.text
    assert "[redacted URL]" in caplog.text


@pytest.mark.integration
def test_request_header_credentials_are_redacted_from_sync_sse_and_ocr_after_rotation(
    mistral_registry: RegistrySpec,
) -> None:
    """The sent key, rather than later mutable adapter state, owns diagnostics."""
    sent_key = "custom-header-mistral-secret"
    adapter = new_adapter()
    transport = FailingSSETransport(response_event(
        "error",
        {"error": {
            "type": "authentication_error",
            "code": sent_key,
            "message": "denied",
        }},
    ))
    adapter._sync_transport = transport
    client = adapter._create_sync_client()
    adapter.api_key = "rotated-adapter-key"
    headers = {"Authorization": f"Bearer {sent_key}"}

    with pytest.raises(LLMAPIAuthorizationError) as stream_error:
        list(client.stream_responses(
            MODEL,
            endpoint="https://api.mistral.ai/v1/responses",
            headers=headers,
            input=[],
            http_error_handler=adapter._handle_http_error,
            stream_error_handler=adapter._handle_stream_error,
        ))

    assert stream_error.value.provider_error is not None
    assert stream_error.value.provider_error.http_status is None
    assert stream_error.value.provider_error.code is None
    assert stream_error.value.provider_error.error_type == "authentication_error"
    assert sent_key not in str(stream_error.value)
    assert QUERY_SECRET not in str(stream_error.value)

    class OCRFailureTransport(SyncTransport):
        request: TransportRequest | None = None

        def post_json(
            self,
            request: TransportRequest,
            *,
            http_error_handler: HTTPErrorHandler | None = None,
        ) -> JSONResponse:
            self.request = request
            assert http_error_handler is not None

            class Response:
                status_code = 403

                @staticmethod
                def json() -> dict[str, Any]:
                    return {"error": {
                        "type": "authentication_error",
                        "code": sent_key,
                        "message": "denied",
                    }}

            error = requests.HTTPError("provider rejected request")
            error.response = Response()
            http_error_handler(error)
            raise AssertionError("Mistral's error handler should raise")

        def post_multipart(self, request: TransportRequest, form: MultipartForm, *,
                           http_error_handler: HTTPErrorHandler | None = None) -> JSONResponse:
            raise AssertionError("OCR uses the JSON transport")

        def post_sse(self, request: TransportRequest, *,
                     http_error_handler: HTTPErrorHandler | None = None,
                     stream_error_handler: StreamErrorHandler | None = None) -> Iterator[SSEEvent]:
            raise AssertionError("this fixture covers OCR only")

    ocr_transport = OCRFailureTransport()
    adapter._sync_transport = ocr_transport
    client = adapter._create_sync_client()
    adapter.api_key = "rotated-again"
    with pytest.raises(LLMAPIAuthorizationError) as ocr_error:
        client.ocr(
            headers=headers,
            payload={"model": "mistral-ocr-latest"},
            timeout_s=None,
            http_error_handler=adapter._handle_http_error,
        )

    assert ocr_transport.request is not None
    assert ocr_transport.request.headers_dict()["Authorization"] == f"Bearer {sent_key}"
    assert ocr_error.value.provider_error is not None
    assert ocr_error.value.provider_error.http_status == 403
    assert ocr_error.value.provider_error.code is None
    assert ocr_error.value.provider_error.error_type == "authentication_error"
    assert sent_key not in str(ocr_error.value)
    assert QUERY_SECRET not in str(ocr_error.value)

    # Caller rules at the prepared OCR boundary use the original code for
    # classification while diagnostics still redact the sent credential.
    adapter.error_rules = adapter.error_rules.extend(
        LLMAPIRateLimitError.rule(codes=(sent_key,))
    )
    client = adapter._create_sync_client()
    with pytest.raises(LLMAPIRateLimitError) as caller_ocr_error:
        client.ocr(
            headers=headers,
            payload={"model": "mistral-ocr-latest"},
            timeout_s=None,
            http_error_handler=adapter._handle_http_error,
        )
    assert caller_ocr_error.value.provider_error is not None
    assert caller_ocr_error.value.provider_error.code is None


@pytest.mark.integration
def test_request_header_credentials_are_redacted_from_async_sse_and_ocr_after_rotation(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_key = "custom-async-header-mistral-secret"
    adapter = new_adapter()
    client = adapter._create_async_client()
    adapter.api_key = "rotated-async-adapter-key"
    headers = {"Authorization": f"Bearer {sent_key}"}
    failed = response_event(
        "error",
        {"error": {
            "type": "authentication_error",
            "code": sent_key,
            "message": "denied",
        }},
    )

    def stream_request(*_args: Any, **kwargs: Any) -> AsyncIterator[SSEEvent]:
        async def events() -> AsyncIterator[SSEEvent]:
            handler = kwargs.get("stream_error_handler")
            assert handler is not None
            handler(failed)
            yield failed

        return events()

    monkeypatch.setattr(mistral_async_client_module, "async_stream_request", stream_request)

    async def check_stream() -> None:
        with pytest.raises(LLMAPIAuthorizationError) as caught:
            async for _ in client.stream_responses(
                MODEL,
                endpoint="https://api.mistral.ai/v1/responses",
                headers=headers,
                input=[],
                http_error_handler=adapter._handle_http_error,
                stream_error_handler=adapter._handle_stream_error,
            ):
                pass
        assert caught.value.provider_error is not None
        assert caught.value.provider_error.code is None
        assert caught.value.provider_error.error_type == "authentication_error"
        assert sent_key not in str(caught.value)
        assert QUERY_SECRET not in str(caught.value)

    asyncio.run(check_stream())

    class Response:
        status_code = 403

        @staticmethod
        def json() -> dict[str, Any]:
            return {"error": {
                "type": "authentication_error",
                "code": sent_key,
                "message": "denied",
            }}

    async def request(_url: str, **kwargs: Any) -> dict[str, Any]:
        handler = kwargs["http_error_handler"]
        error = requests.HTTPError("provider rejected request")
        error.response = Response()
        handler(error)
        raise AssertionError("Mistral's error handler should raise")

    monkeypatch.setattr(mistral_async_client_module, "async_request", request)

    async def check_ocr() -> None:
        with pytest.raises(LLMAPIAuthorizationError) as caught:
            await client.ocr(
                headers=headers,
                payload={"model": "mistral-ocr-latest"},
                timeout_s=None,
                http_error_handler=adapter._handle_http_error,
            )
        assert caught.value.provider_error is not None
        assert caught.value.provider_error.http_status == 403
        assert caught.value.provider_error.code is None
        assert caught.value.provider_error.error_type == "authentication_error"
        assert sent_key not in str(caught.value)
        assert QUERY_SECRET not in str(caught.value)

    asyncio.run(check_ocr())


@pytest.mark.integration
def test_facade_formatter_filters_custom_error_code_on_http_and_sse(
    mistral_registry: RegistrySpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label = "mistral-private-workspace-label"
    adapter = new_adapter()
    adapter._format_diagnostic = lambda value: (
        "[redacted]" if value == label else str(value)
    )

    class Response:
        status_code = 400

        @staticmethod
        def json() -> dict[str, Any]:
            return {"error": {
                "code": label,
                "type": "unknown_safe_type",
                "message": "synthetic provider detail",
            }}

    class ErrorTransport(SyncTransport):
        def post_json(
            self,
            request: TransportRequest,
            *,
            http_error_handler: HTTPErrorHandler | None = None,
        ) -> JSONResponse:
            assert http_error_handler is not None
            error = requests.HTTPError("provider rejected request")
            error.response = Response()
            http_error_handler(error)
            raise AssertionError("the provider handler should raise")

        def post_multipart(self, request: TransportRequest, form: MultipartForm, *,
                           http_error_handler: HTTPErrorHandler | None = None) -> JSONResponse:
            raise AssertionError("this test only exercises JSON requests")

        def post_sse(
            self,
            request: TransportRequest,
            *,
            http_error_handler: HTTPErrorHandler | None = None,
            stream_error_handler: StreamErrorHandler | None = None,
        ) -> Iterator[SSEEvent]:
            assert stream_error_handler is not None
            stream_error_handler(response_event("error", {"error": {
                "code": label,
                "type": "unknown_safe_type",
                "message": "synthetic provider detail",
            }}))
            return iter(())

    adapter._sync_transport = ErrorTransport()
    with pytest.raises(LLMAPIClientError) as http_error:
        adapter.chat(MESSAGE)
    with pytest.raises(LLMAPIClientError) as stream_error:
        list(adapter.stream_chat(MESSAGE))

    for error in (http_error.value, stream_error.value):
        assert error.provider_error is not None
        assert error.provider_error.code is None
        assert error.provider_error.error_type == "unknown_safe_type"

    def async_error_stream(*_args: Any, **kwargs: Any) -> AsyncIterator[SSEEvent]:
        async def events() -> AsyncIterator[SSEEvent]:
            response = Response()
            error = requests.HTTPError("provider rejected request")
            error.response = response
            handler = kwargs["http_error_handler"]
            handler(error)
            yield response_event("response.completed", {"response": {}})

        return events()

    monkeypatch.setattr(
        mistral_async_client_module, "async_stream_request", async_error_stream
    )

    async def check_async_stream_open() -> None:
        with pytest.raises(LLMAPIClientError) as caught:
            async for _ in adapter.astream_chat(MESSAGE):
                pass
        assert caught.value.provider_error is not None
        assert caught.value.provider_error.http_status == 400
        assert caught.value.provider_error.code is None
        assert caught.value.provider_error.error_type == "unknown_safe_type"

    asyncio.run(check_async_stream_open())
