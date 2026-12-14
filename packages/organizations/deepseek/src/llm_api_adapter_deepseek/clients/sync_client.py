"""Synchronous DeepSeek Responses client. The ``DeepSeekSyncClient`` alias remains available."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping

from llm_api_adapter.errors.llm_api_error import (
    LLMAPIError,
    LLMAPIAuthorizationError,
    LLMAPIClientError,
)
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_diagnostics import error_fields
from llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
)
from llm_api_adapter.llms.transports import (
    JSONResponse,
    SSEEvent,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
)
from ..files import (
    DEEPSEEK_BASE_URL,
    FILE_UPLOAD_FAILURE as _FILE_UPLOAD_FAILURE,
    upload_pdf_sync,
)
from ..errors import (
    DeepSeekPDFContext,
    copy_deepseek_error,
    prepare_pdf_request,
    redact_pdf_error,
    sanitize_pdf_event,
    select_deepseek_error,
    terminal_provider_fields,
)


DEEPSEEK_RESPONSES_URL = f"{DEEPSEEK_BASE_URL}/responses"
_FORMATTER_UNSET = object()


class _DeepSeekSyncRequestBinding(LLMClientBase):
    """Adapt completed and streaming dispatch to DeepSeek's native client."""

    def __init__(
        self,
        client: "DeepSeekResponsesSyncClient",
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

    _generate = OpenAICompatibleSyncClient._generate
    _generate_stream = OpenAICompatibleSyncClient._generate_stream

    @staticmethod
    def _should_use_responses_api(model: str) -> bool:
        del model
        return True

    def complete(self, model: str, timeout: float | None = None, **parameters: Any):
        self._on_completed_dispatch()
        request_client = self._client
        context = self._pdf_context
        if context is not None:
            request_client, context, request_key = prepare_pdf_request(self._client, context)
        try:
            return request_client.create(model=model, timeout=timeout, **parameters)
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
        return _PDFSafeSyncStream(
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
class DeepSeekResponsesSyncClient(OpenAICompatibleSyncClient):
    """Use Core's compatible JSON/SSE engines with native DeepSeek policy.

    Retain native dataclass order with ``transport`` before ``endpoint`` and
    exclude Core-only fields from native dataclass introspection.
    """

    api_key: str
    transport: str = "requests"
    endpoint: str = DEEPSEEK_RESPONSES_URL
    _sync_transport: SyncTransport = field(init=False, repr=False, compare=False)
    __match_args__ = ("api_key", "transport", "endpoint")

    def __init__(
        self,
        api_key: str,
        transport: str = "requests",
        endpoint: str = DEEPSEEK_RESPONSES_URL,
    ) -> None:
        self.api_key = api_key
        self.transport = transport
        self.endpoint = endpoint
        self._api_variant_override = "responses"
        self._diagnostic_formatter = None
        self.__post_init__()

    def __repr__(self) -> str:
        """Retain the old opaque object representation without credential data."""
        return object.__repr__(self)

    @classmethod
    def _create_native_client(
        cls,
        api_key: str,
        transport: str = "requests",
        endpoint: str = DEEPSEEK_RESPONSES_URL,
    ) -> DeepSeekResponsesSyncClient:
        """Create the reusable native client and its patchable transport."""
        return cls(api_key=api_key, transport=transport, endpoint=endpoint)

    @staticmethod
    def _format_diagnostic(value: object) -> object:
        """Provide Core transports a class-callable native passthrough."""
        return value

    def _create_sync_transport(self, transport: str) -> SyncTransport:
        """Create the transport through the native module patch point."""
        return create_sync_transport(transport)

    @classmethod
    def _create_sync_client(
        cls,
        client: "DeepSeekResponsesSyncClient",
        *,
        on_completed_dispatch: Callable[[], None],
        pdf_context: DeepSeekPDFContext | None = None,
        error_rules=None,
    ) -> _DeepSeekSyncRequestBinding:
        return _DeepSeekSyncRequestBinding(
            client,
            on_completed_dispatch=on_completed_dispatch,
            pdf_context=pdf_context,
            error_rules=error_rules,
        )

    def create(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Create a Responses result through the inherited JSON engine."""
        payload = _generation_payload(model, parameters)
        response: JSONResponse = self._send_request(self.endpoint, payload, timeout)
        result = response.json()
        return _completed_result(result)

    def stream(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> Iterator[SSEEvent]:
        """Call post_sse immediately and defer HTTP opening until iteration."""
        request = self._create_transport_request(model, parameters, timeout)
        request_key = self._api_key_from_headers(request.headers)
        view = _DeepSeekRequestView(self, request, None)
        view._pdf_context = getattr(self, "_pdf_context", None)
        custom_http_handler = self._handle_http_error
        custom_stream_handler = self._handle_stream_error
        events = _CloseableSSEIterator(
            self._sync_transport.post_sse(
                request,
                http_error_handler=(
                    custom_http_handler
                    if getattr(custom_http_handler, "__func__", None)
                    is not DeepSeekResponsesSyncClient._handle_http_error
                    else view._handle_http_error
                ),
                stream_error_handler=(
                    custom_stream_handler
                    if getattr(custom_stream_handler, "__func__", None)
                    is not DeepSeekResponsesSyncClient._handle_stream_error
                    else view._handle_stream_error
                ),
            ),
        )
        view._sync_transport = _CloseableSyncTransport(events)
        return _CloseableSyncStream(
            view._stream_request(request.url, request.payload, request.timeout),
            events,
            request_key,
            view._handle_terminal_error,
        )

    def _upload_pdf(self, content: bytes, timeout: float | None = None) -> str:
        """Upload one PDF and return its private provider receipt."""
        request_api_key = self.api_key
        formatter = self._diagnostic_formatter
        return upload_pdf_sync(
            content,
            api_key=request_api_key,
            transport=self._sync_transport,
            timeout=timeout,
            http_error_handler=lambda error: self._handle_file_upload_http_error(
                error,
                request_api_key=request_api_key,
                formatter=formatter,
                additional_api_keys=(request_api_key,),
            ),
        )

    def _upload_pdfs(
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
                receipts.append(client._upload_pdf(content, timeout))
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

    def _create_transport_request(
        self,
        model: str,
        parameters: Mapping[str, Any],
        timeout: float | None,
    ) -> TransportRequest:
        """Snapshot the call-time route, headers, payload and timeout."""
        return TransportRequest(
            url=self.endpoint,
            headers=self._headers(),
            payload=_generation_payload(model, parameters, stream=True),
            timeout=timeout,
        )

    def _handle_file_upload_http_error(
        self,
        error: Any,
        *,
        request_api_key: str | None = None,
        formatter: Any = _FORMATTER_UNSET,
        additional_api_keys: tuple[str, ...] = (),
    ) -> None:
        status_code, code, error_type, detail = self._http_error_details(error)
        selected_formatter = (
            self._diagnostic_formatter
            if formatter is _FORMATTER_UNSET
            else formatter
        )
        self._raise_mapped_error(
            status_code=status_code,
            code=code,
            error_type=error_type,
            detail=detail,
            public_detail=_FILE_UPLOAD_FAILURE,
            api_key=self._api_key_from_http_error(error) or request_api_key or self.api_key,
            additional_api_keys=additional_api_keys or (self.api_key,),
            formatter=selected_formatter,
        )

    @staticmethod
    def _is_failed_stream_event(event: SSEEvent) -> bool:
        """Leave DeepSeek's semantic response.failed event to native parsing."""
        del event
        return False

    def _handle_http_error(self, error: Any) -> None:
        status_code, code, error_type, detail = self._http_error_details(error)
        self._raise_mapped_error(
            status_code=status_code,
            code=code,
            error_type=error_type,
            detail=detail,
            api_key=self._api_key_from_http_error(error) or self.api_key,
            additional_api_keys=(
                *getattr(self, "_additional_api_keys", ()),
                self.api_key,
            ),
            formatter=self._diagnostic_formatter,
        )

    @staticmethod
    def _http_error_details(
        error: Any,
    ) -> tuple[int | None, Any, Any, str]:
        """Extract status, provider code, and useful detail from an HTTP error."""
        response = getattr(error, "response", None)
        raw_status = getattr(response, "status_code", None)
        status_code = (
            raw_status
            if isinstance(raw_status, int) and not isinstance(raw_status, bool)
            else None
        )

        payload: Mapping[str, Any] = {}
        unread_body = False
        if response is not None:
            try:
                candidate = response.json()
                if isinstance(candidate, Mapping):
                    payload = candidate
            except Exception as body_error:
                unread_body = type(body_error).__name__ == "ResponseNotRead"
                payload = {}

        error_data = payload.get("error")
        if isinstance(error_data, Mapping):
            raw_code = error_data.get("code")
            raw_type = error_data.get("type")
            raw_detail = (
                error_data.get("message")
                or error_data.get("detail")
                or error_data.get("error")
            )
        else:
            raw_code = payload.get("code")
            raw_type = payload.get("type")
            raw_detail = (
                payload.get("message")
                or payload.get("detail")
                or error_data
            )

        if not raw_detail and response is not None:
            try:
                raw_detail = getattr(response, "text", None)
            except Exception as body_error:
                unread_body = unread_body or type(body_error).__name__ == "ResponseNotRead"
                raw_detail = None
        if raw_detail:
            detail = str(raw_detail)
        elif unread_body and status_code is not None:
            detail = f"DeepSeek HTTP error with status {status_code}"
        else:
            detail = str(error)
        return (
            status_code,
            raw_code,
            raw_type,
            detail,
        )

    def _handle_stream_error(self, event: SSEEvent) -> None:
        """Map a provider error event through Core's normalized hierarchy."""
        payload = event.data if isinstance(event.data, Mapping) else {}
        response_data = payload.get("response")
        response_error = (
            response_data.get("error")
            if isinstance(response_data, Mapping)
            else None
        )
        error_data = payload.get("error")
        if not isinstance(error_data, Mapping):
            error_data = response_error
        if not isinstance(error_data, Mapping):
            error_data = payload
        raw_code, raw_type, raw_detail = error_fields(error_data)
        matching_type = raw_type or raw_code
        if error_data is payload and raw_type == "error":
            raw_type = None
        if not raw_detail:
            raw_detail = error_data.get("detail")
        detail = (
            str(raw_detail)
            if raw_detail
            else "DeepSeek Responses stream failed"
        )
        self._raise_mapped_error(
            status_code=None,
            code=raw_code,
            error_type=raw_type,
            detail=detail,
            api_key=self.api_key,
            additional_api_keys=(
                *getattr(self, "_additional_api_keys", ()),
                self.api_key,
            ),
            formatter=self._diagnostic_formatter,
            matching_type=matching_type,
        )

    def _handle_terminal_error(
        self,
        *,
        terminal_payload: Mapping[str, Any] | None,
        detail: str,
        pdf_context: DeepSeekPDFContext | None = None,
        raw_provider_fields: tuple[Any, Any] | None = None,
    ) -> None:
        """Select the established terminal fallback and attach safe fields."""
        pdf_context = pdf_context or getattr(self, "_pdf_context", None)
        raw_error = {}
        if isinstance(terminal_payload, Mapping):
            response = terminal_payload.get("response")
            response_error = response.get("error") if isinstance(response, Mapping) else None
            payload_error = terminal_payload.get("error")
            extracted = response_error if isinstance(response_error, Mapping) else payload_error
            raw_error = extracted if isinstance(extracted, Mapping) else {}
        raw_code, raw_type = raw_provider_fields if isinstance(raw_provider_fields, tuple) and len(raw_provider_fields) == 2 else (
            raw_error.get("code"), raw_error.get("type")
        )
        diagnostic_keys = (
            self.api_key,
            *(pdf_context.upload_ids if pdf_context else ()),
        )
        selected = select_deepseek_error(
            status_code=None,
            code=raw_code,
            received_type=raw_type,
            matching_type=raw_type or raw_code,
            detail=detail,
            api_key=diagnostic_keys,
            formatter=self._diagnostic_formatter,
            additional_api_keys=getattr(self, "_additional_api_keys", ()),
            pdf_contents=pdf_context.pdf_contents if pdf_context else (),
            diagnostic_code=raw_error.get("code"),
            diagnostic_type=raw_error.get("type"),
            selector=self.error_rules.select,
            match_provider_fields=False,
        )
        if pdf_context is not None and getattr(selected, "_deepseek_caller_message", False):
            sensitive_values = (*pdf_context.api_keys, *pdf_context.upload_ids)
            selected = copy_deepseek_error(
                selected,
                detail=selected.detail or detail,
                provider_error=selected.provider_error,
                api_key=self.api_key,
                additional_sensitive_values=sensitive_values,
                pdf_contents=pdf_context.pdf_contents,
            )
        raise selected

    def _terminal_error_handler_for_source(
        self, raw_events: Any, *, pdf_context: DeepSeekPDFContext | None = None
    ):
        """Bind terminal diagnostics to the request state for an injected source."""
        handler = getattr(raw_events, "_terminal_error_handler", None)
        if handler is not None:
            if pdf_context is not None and getattr(raw_events, "_pdf_context", None) is not None:
                return handler
            if pdf_context is not None:
                request_client = copy(getattr(handler, "__self__", self))
                request_client._additional_api_keys = (
                    *getattr(request_client, "_additional_api_keys", ()),
                    self.api_key,
                )
                request_client._pdf_context = pdf_context.with_request_key(
                    request_client.api_key
                )
                return request_client._handle_terminal_error
            return handler
        request_api_key = getattr(raw_events, "_request_api_key", None)
        if not request_api_key:
            headers = self._headers()
            request_api_key = self._api_key_from_headers(headers)
        request_client = copy(self)
        request_client._additional_api_keys = (self.api_key,)
        if request_api_key:
            request_client.api_key = request_api_key
        if pdf_context is not None:
            request_client._pdf_context = pdf_context.with_request_key(request_api_key)
        return request_client._handle_terminal_error

    def _raise_mapped_error(
        self,
        *,
        status_code: int | None,
        code: Any = None,
        error_type: Any = None,
        detail: str,
        public_detail: str | None = None,
        api_key: str | None = None,
        additional_api_keys: tuple[str, ...] = (),
        formatter: Any = _FORMATTER_UNSET,
        matching_type: Any = None,
    ) -> None:
        """Select a native category while preserving the old policy priority."""
        pdf_context = getattr(self, "_pdf_context", None)
        request_key = self.api_key if api_key is None else api_key
        diagnostic_key: str | tuple[str, ...] = (
            (request_key, *pdf_context.upload_ids)
            if pdf_context is not None
            else request_key
        )
        selected = select_deepseek_error(
            status_code=status_code,
            code=code,
            received_type=error_type,
            matching_type=matching_type,
            detail=detail,
            api_key=diagnostic_key,
            formatter=(
                self._diagnostic_formatter
                if formatter is _FORMATTER_UNSET
                else formatter
            ),
            public_detail=public_detail,
            additional_api_keys=additional_api_keys,
            pdf_contents=(
                pdf_context.pdf_contents if pdf_context is not None else ()
            ),
            selector=self.error_rules.select,
        )
        raise selected

class _DeepSeekRequestView(DeepSeekResponsesSyncClient):
    """Per-request native view that supplies a captured request to Core."""

    def __init__(
        self,
        client: DeepSeekResponsesSyncClient,
        request: TransportRequest,
        events: "_CloseableSSEIterator | None",
    ) -> None:
        self.api_key = client._api_key_from_headers(request.headers)
        self._additional_api_keys = (client.api_key,)
        self.transport = client.transport
        self.endpoint = request.url
        self._api_variant_override = "responses"
        self._diagnostic_formatter = client._diagnostic_formatter
        self.error_rules = client.error_rules
        self._sync_transport = (
            _CloseableSyncTransport(events) if events is not None else None
        )
        self._request = request

    def _headers(self) -> dict[str, str]:
        return self._request.headers_dict()


class _PDFSafeSyncStream:
    """Sanitize provider events and failures for one PDF request stream."""

    def __init__(self, events: Iterator[SSEEvent], context: DeepSeekPDFContext, request_api_key: str, *, terminal_error_handler=None) -> None:
        self._source = events
        self._events = iter(events)
        self._context = context
        self._request_api_key = request_api_key
        self._pdf_context = context
        self._terminal_match_fields: tuple[Any, Any] | None = None
        self._terminal_error_handler = (
            self._handle_terminal_error if terminal_error_handler is not None else None
        )
        self._terminal_handler = terminal_error_handler

    def __iter__(self):
        return self

    def __next__(self):
        try:
            event = next(self._events)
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

    def close(self):
        closed = set()
        for value in (self._events, self._source):
            if id(value) in closed:
                continue
            closed.add(id(value))
            close = getattr(value, "close", None)
            if callable(close):
                close()


class _CloseableSyncTransport:
    """Return the source selected at stream-call time through Core's interface."""

    def __init__(self, source: "_CloseableSSEIterator") -> None:
        self._source = source

    def post_sse(
        self,
        request: TransportRequest,
        *,
        http_error_handler: Any = None,
        stream_error_handler: Any = None,
    ) -> Iterator[SSEEvent]:
        del request, http_error_handler, stream_error_handler
        return self._source


class _CloseableSSEIterator:
    """Bind one native SSE source to Core and own its idempotent cleanup."""

    def __init__(self, events: Iterator[SSEEvent]) -> None:
        self._events = events
        self._closed = False
        self._iteration_failed = False

    def __iter__(self) -> "_CloseableSSEIterator":
        return self

    def __next__(self) -> SSEEvent:
        try:
            return next(self._events)
        except StopIteration:
            raise
        except BaseException:
            self._iteration_failed = True
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._events, "close", None)
        if not callable(close):
            return
        try:
            close()
        except BaseException:
            if not self._iteration_failed:
                raise


class _CloseableSyncStream:
    """Expose Core's stream and own its source from the instant of return."""

    def __init__(
        self,
        events: Iterator[SSEEvent],
        source: _CloseableSSEIterator,
        request_api_key: str = "",
        terminal_error_handler: Callable[..., None] | None = None,
    ) -> None:
        self._events = events
        self._source = source
        self._request_api_key = request_api_key
        self._terminal_error_handler = terminal_error_handler

    def __iter__(self) -> "_CloseableSyncStream":
        return self

    def __next__(self) -> SSEEvent:
        return next(self._events)

    def close(self) -> None:
        close = getattr(self._events, "close", None)
        try:
            if callable(close):
                close()
        finally:
            self._source.close()


DeepSeekResponsesSyncClient.__dataclass_fields__ = {
    name: DeepSeekResponsesSyncClient.__dataclass_fields__[name]
    for name in ("api_key", "transport", "endpoint", "_sync_transport")
}


DeepSeekSyncClient = DeepSeekResponsesSyncClient


def _generation_payload(
    model: str,
    parameters: Mapping[str, Any],
    *,
    stream: bool = False,
) -> dict[str, Any]:
    payload = {"model": model, **parameters}
    if stream:
        payload = deepcopy(payload)
        payload["stream"] = True
    return payload


def _completed_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise LLMAPIClientError(
            detail="DeepSeek Responses API returned a non-object response",
        )
    return result


__all__ = [
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_RESPONSES_URL",
    "DeepSeekResponsesSyncClient",
    "DeepSeekSyncClient",
]
