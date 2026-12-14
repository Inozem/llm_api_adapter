"""Asynchronous client for DeepSeek's official Responses API."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Mapping

from llm_api_adapter.errors.llm_api_error import LLMAPIError
from llm_api_adapter.llms.base_client import LLMClientBase

from llm_api_adapter.llms.async_streaming import (
    async_multipart_request,
    async_request,
    async_stream_request,
)
from llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from llm_api_adapter.llms.transports import SSEEvent

from ..files import upload_pdf_async
from ..errors import (
    DeepSeekPDFContext,
    prepare_pdf_request,
    redact_pdf_error,
    sanitize_pdf_event,
    terminal_provider_fields,
)
from .sync_client import (
    DEEPSEEK_RESPONSES_URL,
    DeepSeekResponsesSyncClient,
    _completed_result,
    _generation_payload,
)


class _DeepSeekAsyncRequestBinding(LLMClientBase):
    """Adapt completed and streaming dispatch to DeepSeek's native client."""

    def __init__(
        self,
        client: "DeepSeekResponsesAsyncClient",
        *,
        on_completed_dispatch: Callable[[], None],
        pdf_context: DeepSeekPDFContext | None = None,
        error_rules=None,
    ) -> None:
        self._client = copy(client)
        if error_rules is not None:
            self._client.error_rules = error_rules
        self._on_completed_dispatch = on_completed_dispatch
        self._pdf_context = pdf_context

    _generate = OpenAICompatibleAsyncClient._generate
    _generate_stream = OpenAICompatibleAsyncClient._generate_stream

    @staticmethod
    def _should_use_responses_api(model: str) -> bool:
        del model
        return True

    async def complete(self, model: str, timeout: float | None = None, **parameters: Any):
        self._on_completed_dispatch()
        request_client = self._client
        context = self._pdf_context
        if context is not None:
            request_client, context, _request_key = prepare_pdf_request(self._client, context)
        try:
            return await request_client.create(model=model, timeout=timeout, **parameters)
        except LLMAPIError as error:
            if context is not None:
                raise redact_pdf_error(error, context) from None
            raise

    def stream(self, model: str, timeout: float | None = None, **parameters: Any):
        if self._pdf_context is None:
            return self._client.stream(model=model, timeout=timeout, **parameters)
        request_client, context, request_key = prepare_pdf_request(self._client, self._pdf_context)
        try:
            events = request_client.stream(model=model, timeout=timeout, **parameters)
        except LLMAPIError as error:
            raise redact_pdf_error(error, context) from None
        return _PDFSafeAsyncStream(
            events,
            context,
            request_key,
            terminal_error_handler=getattr(events, "_terminal_error_handler", None),
        )

    def _terminal_error_handler_for_source(self, events: Any):
        return self._client._terminal_error_handler_for_source(
            events,
            pdf_context=self._pdf_context,
        )


@dataclass(repr=False, init=False)
class DeepSeekResponsesAsyncClient(OpenAICompatibleAsyncClient):
    """Use Core's async engines with native DeepSeek request policy."""

    api_key: str
    endpoint: str = DEEPSEEK_RESPONSES_URL
    __match_args__ = ("api_key", "endpoint")

    def __init__(
        self,
        api_key: str,
        endpoint: str = DEEPSEEK_RESPONSES_URL,
    ) -> None:
        """Retain the native constructor without creating a sync transport."""
        self.api_key = api_key
        self.endpoint = endpoint
        self._api_variant_override = "responses"
        self._diagnostic_formatter = None

    def __repr__(self) -> str:
        """Retain the opaque native representation without credential data."""
        return object.__repr__(self)

    @classmethod
    def _create_native_client(
        cls,
        api_key: str,
        endpoint: str = DEEPSEEK_RESPONSES_URL,
    ) -> DeepSeekResponsesAsyncClient:
        """Create the reusable native async client without sync transport state."""
        return cls(api_key=api_key, endpoint=endpoint)

    @classmethod
    def _create_async_client(
        cls,
        client: "DeepSeekResponsesAsyncClient",
        *,
        on_completed_dispatch: Callable[[], None],
        pdf_context: DeepSeekPDFContext | None = None,
        error_rules=None,
    ) -> _DeepSeekAsyncRequestBinding:
        return _DeepSeekAsyncRequestBinding(
            client,
            on_completed_dispatch=on_completed_dispatch,
            pdf_context=pdf_context,
            error_rules=error_rules,
        )

    async def create(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Create a Responses result through Core's inherited JSON engine."""
        result = await self._send_request(
            self.endpoint,
            _generation_payload(model, parameters),
            timeout,
        )
        return _completed_result(result)

    def stream(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> AsyncIterator[SSEEvent]:
        """Bind native request data before returning Core's lazy stream."""
        endpoint = self.endpoint
        headers = self._headers()
        api_key = self._api_key_from_headers(headers)
        payload = _generation_payload(model, parameters, stream=True)
        http_error_handler = self._handle_http_error
        stream_error_handler = self._handle_stream_error
        view = _DeepSeekAsyncRequestView(
            api_key=api_key,
            endpoint=endpoint,
            headers=headers,
            events=None,
            additional_api_keys=(self.api_key,),
            diagnostic_formatter=self._diagnostic_formatter,
            error_rules=self.error_rules,
        )
        view._pdf_context = getattr(self, "_pdf_context", None)
        if getattr(http_error_handler, "__func__", None) is DeepSeekResponsesAsyncClient._handle_http_error:
            http_error_handler = view._handle_http_error
        if getattr(stream_error_handler, "__func__", None) is DeepSeekResponsesAsyncClient._handle_stream_error:
            stream_error_handler = view._handle_stream_error
        events = async_stream_request(
            endpoint,
            headers=headers,
            payload=payload,
            timeout=timeout,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
        )
        source = _CloseableAsyncIterator(events)
        view._events = source
        return _CloseableAsyncStream(
            view._stream_request(endpoint, payload, timeout),
            source,
            api_key,
            view._handle_terminal_error,
        )

    async def _upload_pdf(
        self,
        content: bytes,
        timeout: float | None = None,
    ) -> str:
        """Upload one PDF asynchronously and return its private receipt."""
        request_api_key = self.api_key
        formatter = self._diagnostic_formatter
        return await upload_pdf_async(
            content,
            api_key=request_api_key,
            timeout=timeout,
            http_error_handler=lambda error: self._handle_file_upload_http_error(
                error,
                request_api_key=request_api_key,
                formatter=formatter,
                additional_api_keys=(request_api_key,),
            ),
            multipart_request=async_multipart_request,
        )

    async def _upload_pdfs(
        self,
        contents: tuple[bytes, ...],
        timeout: float | None,
        *,
        pdf_context: DeepSeekPDFContext | None,
        error_rules=None,
    ) -> tuple[str, ...]:
        client = copy(self)
        if error_rules is not None:
            client.error_rules = error_rules
        receipts = []
        if pdf_context is not None:
            pdf_context = pdf_context.with_request_key(client.api_key)
        try:
            for content in contents:
                receipts.append(await client._upload_pdf(content, timeout))
            return tuple(receipts)
        except LLMAPIError as error:
            if pdf_context is not None:
                context = DeepSeekPDFContext(
                    api_keys=pdf_context.api_keys,
                    upload_ids=tuple(receipts),
                    pdf_contents=pdf_context.pdf_contents,
                )
                raise redact_pdf_error(error, context) from None
            raise

    _handle_file_upload_http_error = DeepSeekResponsesSyncClient._handle_file_upload_http_error

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        """Resolve the native module JSON patch point for each invocation."""
        return await async_request(*args, **kwargs)

    _http_error_details = staticmethod(DeepSeekResponsesSyncClient._http_error_details)
    _handle_http_error = DeepSeekResponsesSyncClient._handle_http_error
    _handle_stream_error = DeepSeekResponsesSyncClient._handle_stream_error
    _handle_terminal_error = DeepSeekResponsesSyncClient._handle_terminal_error
    _terminal_error_handler_for_source = DeepSeekResponsesSyncClient._terminal_error_handler_for_source
    _raise_mapped_error = DeepSeekResponsesSyncClient._raise_mapped_error


class _DeepSeekAsyncRequestView(DeepSeekResponsesAsyncClient):
    """Bind one native async stream to Core without shared client state."""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        headers: Mapping[str, str],
        events: AsyncIterator[SSEEvent] | None,
        additional_api_keys: tuple[str, ...] = (),
        diagnostic_formatter=None,
        error_rules=None,
    ) -> None:
        super().__init__(api_key, endpoint)
        self._headers_snapshot = dict(headers)
        self._events = events
        self._additional_api_keys = additional_api_keys
        self._diagnostic_formatter = diagnostic_formatter
        if error_rules is not None:
            self.error_rules = error_rules

    def _headers(self) -> dict[str, str]:
        return dict(self._headers_snapshot)

    def _get_async_stream_request(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterator[SSEEvent]:
        del args, kwargs
        return self._events

    @staticmethod
    def _is_failed_stream_event(event: SSEEvent) -> bool:
        """Leave DeepSeek semantic failure events to native response parsing."""
        del event
        return False


class _PDFSafeAsyncStream:
    """Sanitize provider events and failures for one async PDF stream."""

    def __init__(self, events: AsyncIterator[SSEEvent], context: DeepSeekPDFContext, request_api_key: str, *, terminal_error_handler=None) -> None:
        self._source = events
        self._events = events.__aiter__()
        self._context = context
        self._request_api_key = request_api_key
        self._pdf_context = context
        self._terminal_match_fields: tuple[Any, Any] | None = None
        self._terminal_handler = terminal_error_handler
        self._terminal_error_handler = (
            self._handle_terminal_error if terminal_error_handler is not None else None
        )

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            event = await self._events.__anext__()
        except StopAsyncIteration:
            raise
        except LLMAPIError as error:
            raise redact_pdf_error(error, self._context) from None
        event_type = event.event or (
            event.data.get("type") if isinstance(event.data, Mapping) else None
        )
        if event_type in {"response.failed", "response.incomplete", "response.cancelled"}:
            if self._terminal_match_fields is None:
                payload = event.data if isinstance(event.data, Mapping) else {}
                self._terminal_match_fields = terminal_provider_fields(payload)
        return sanitize_pdf_event(event, self._context)

    def _handle_terminal_error(self, *, terminal_payload, detail):
        return self._terminal_handler(
            terminal_payload=terminal_payload,
            detail=detail,
            pdf_context=self._context,
            raw_provider_fields=self._terminal_match_fields,
        )

    async def aclose(self):
        closed = set()
        for value in (self._events, self._source):
            if id(value) in closed:
                continue
            closed.add(id(value))
            close = getattr(value, "aclose", None)
            if callable(close):
                await close()


class _CloseableAsyncIterator:
    """Adapt an async source with close-once, error-preserving cleanup."""

    def __init__(self, events: AsyncIterator[SSEEvent]) -> None:
        self._events = events
        self._closed = False
        self._iteration_failed = False

    def __aiter__(self) -> "_CloseableAsyncIterator":
        return self

    async def __anext__(self) -> SSEEvent:
        try:
            return await self._events.__anext__()
        except StopAsyncIteration:
            raise
        except BaseException:
            self._iteration_failed = True
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._events, "aclose", None)
        if not callable(close):
            return
        try:
            await close()
        except BaseException:
            if self._iteration_failed:
                return
            raise


class _CloseableAsyncStream:
    """Expose Core's stream and own the source from the instant of return."""

    def __init__(
        self,
        events: AsyncIterator[SSEEvent],
        source: _CloseableAsyncIterator,
        request_api_key: str = "",
        terminal_error_handler: Callable[..., None] | None = None,
    ) -> None:
        self._events = events
        self._source = source
        self._request_api_key = request_api_key
        self._terminal_error_handler = terminal_error_handler

    def __aiter__(self) -> "_CloseableAsyncStream":
        return self

    async def __anext__(self) -> SSEEvent:
        return await self._events.__anext__()

    async def aclose(self) -> None:
        await self._events.aclose()
        await self._source.aclose()


DeepSeekResponsesAsyncClient.__dataclass_fields__ = {
    name: DeepSeekResponsesAsyncClient.__dataclass_fields__[name]
    for name in ("api_key", "endpoint")
}


DeepSeekAsyncClient = DeepSeekResponsesAsyncClient


__all__ = ["DeepSeekResponsesAsyncClient", "DeepSeekAsyncClient"]
