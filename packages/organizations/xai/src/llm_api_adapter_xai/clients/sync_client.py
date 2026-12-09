from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field, fields
import sys
from typing import Any, Callable, Iterator, Mapping, Optional

from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)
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
from llm_api_adapter.models.messages.chat_message import Messages
from llm_api_adapter.models.messages.file_parts import DocumentPart
from .. import files as _files
from .. import documents as _documents


_XAI_RESPONSES_URL = "https://api.x.ai/v1/responses"
_PENDING_COMPLETED_REQUEST = "_xai_pending_completed_request"


@dataclass(frozen=True, repr=False)
class _PreparedResponsesRequest:
    """Provider parameters and document inputs for one request."""

    parameters: dict[str, Any]
    normalized_messages: Messages
    document_uploads: tuple[DocumentPart, ...]
    document_slots: tuple[_documents._PDFSlot, ...]


@dataclass(frozen=True, repr=False)
class _XAIGenerationRequest:
    """Capture the common generation inputs before provider side effects."""

    model: str
    timeout: Optional[float]
    prepared: _PreparedResponsesRequest
    parameters: dict[str, Any] = field(repr=False)


@dataclass(frozen=True, repr=False)
class _BoundNativeStreamEvent:
    """Carry invocation-local error policy beside an otherwise native event."""

    source_event: Any = field(repr=False)
    error_handler: Any = field(repr=False)

    @property
    def event(self):
        return self.source_event.event

    @property
    def data(self):
        return self.source_event.data

    @property
    def done(self):
        return self.source_event.done


@dataclass(repr=False)
class _XAIRequestBinding:
    """Bind native request callables before provider-side effects."""

    client: Any = field(repr=False)
    create: Any = field(repr=False)
    upload_file: Any = field(repr=False)
    serialize_input: Callable[..., list[dict[str, Any]]] = field(repr=False)
    stream_source: Any = field(default=None, repr=False)
    async_mode: bool = False

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    def complete(self, *, model: str, timeout: Optional[float], **parameters: Any):
        prepared = parameters.pop(_PENDING_COMPLETED_REQUEST)
        return self._generate(
            _XAIGenerationRequest(
                model=model,
                timeout=timeout,
                prepared=prepared,
                parameters=parameters,
            ),
        )

    def _generate(self, request: _XAIGenerationRequest):
        if self.async_mode:
            return self._acomplete(request)
        return self._complete(request)

    def _complete(self, request: _XAIGenerationRequest):
        model, timeout = request.model, request.timeout
        prepared, parameters = request.prepared, dict(request.parameters)
        parameters.update(prepared.parameters)
        uploaded_ids = _documents._upload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        materialized = _documents._materialize_responses_parameters(
            parameters,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            self.serialize_input,
        )
        return self.create(model=model, timeout=timeout, **materialized)

    async def _acomplete(self, request: _XAIGenerationRequest):
        model, timeout = request.model, request.timeout
        prepared, parameters = request.prepared, dict(request.parameters)
        parameters.update(prepared.parameters)
        uploaded_ids = await _documents._aupload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        materialized = _documents._materialize_responses_parameters(
            parameters,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            self.serialize_input,
        )
        return await self.create(model=model, timeout=timeout, **materialized)

    def stream(self, *, model: str, timeout: Optional[float] = None, **parameters: Any):
        prepared = parameters.pop(_PENDING_COMPLETED_REQUEST)
        return self._generate_stream(
            _XAIGenerationRequest(
                model=model,
                timeout=timeout,
                prepared=prepared,
                parameters=parameters,
            ),
        )

    def _generate_stream(self, request: _XAIGenerationRequest):
        if self.async_mode:
            return self._astream(request)
        return self._stream(request)

    def _stream(self, request: _XAIGenerationRequest):
        def events():
            source = None
            try:
                parameters = self._materialize_stream_request(
                    request.prepared,
                    request.parameters,
                    request.timeout,
                )
                source = self.stream_source(
                    model=request.model,
                    timeout=request.timeout,
                    **parameters,
                )
                for event in source:
                    yield _BoundNativeStreamEvent(
                        event,
                        self.client._handle_stream_error,
                    )
            except BaseException:
                self._close_source(source, suppress=True)
                raise
            else:
                self._close_source(source, suppress=False)

        return events()

    def _astream(self, request: _XAIGenerationRequest):
        async def events():
            source = None
            try:
                parameters = await self._amaterialize_stream_request(
                    request.prepared,
                    request.parameters,
                    request.timeout,
                )
                source = self.stream_source(
                    model=request.model,
                    timeout=request.timeout,
                    **parameters,
                )
                async for event in source:
                    yield _BoundNativeStreamEvent(
                        event,
                        self.client._handle_stream_error,
                    )
            except BaseException:
                await self._aclose_source(source, suppress=True)
                raise
            else:
                await self._aclose_source(source, suppress=False)

        return events()

    @staticmethod
    def _stream_parameters(prepared, parameters):
        request = dict(parameters)
        request.update(prepared.parameters)
        request.pop("reasoning_effort", None)
        if "max_tokens" in request:
            request["max_output_tokens"] = request.pop("max_tokens")
        return request

    def _materialize_stream_request(self, prepared, parameters, timeout):
        request = self._stream_parameters(prepared, parameters)
        uploaded_ids = _documents._upload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        return _documents._materialize_responses_parameters(
            request,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            self.serialize_input,
        )

    async def _amaterialize_stream_request(self, prepared, parameters, timeout):
        request = self._stream_parameters(prepared, parameters)
        uploaded_ids = await _documents._aupload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        return _documents._materialize_responses_parameters(
            request,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            self.serialize_input,
        )

    @staticmethod
    def _close_source(source, *, suppress):
        close = getattr(source, "close", None)
        if not callable(close):
            return
        try:
            close()
        except BaseException:
            if not suppress:
                raise

    @staticmethod
    async def _aclose_source(source, *, suppress):
        close = getattr(source, "aclose", None)
        if not callable(close):
            return
        try:
            await close()
        except BaseException:
            if not suppress:
                raise


def _build_responses_payload(
    model: str,
    parameters: Mapping[str, Any],
    *,
    streaming: bool = False,
) -> dict[str, Any]:
    payload = {"model": model, **parameters}
    if streaming:
        payload.update(
            stream=True,
            stream_options={"include_usage": True},
        )
    return payload


@dataclass(repr=False)
class XAIResponsesSyncClient(OpenAICompatibleSyncClient):
    """Native xAI Responses client using shared execution.

    Preserves the full-resource URL, raw calls, native Files uploads, and xAI errors.
    """

    def _create_sync_transport(self, transport: str) -> SyncTransport:
        """Use xAI's module-level transport factory so it can be patched."""
        return create_sync_transport(transport)

    def create(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        payload = self.complete(model=model, timeout=timeout, **parameters)
        if not isinstance(payload, dict):
            raise LLMAPIClientError(
                detail="xAI Responses API returned a non-object response",
            )
        return payload

    def responses(
        self,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> Any:
        response: JSONResponse = self._send_request(
            self.endpoint,
            _build_responses_payload(model, parameters),
            timeout,
        )
        return response.json()

    def stream(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> Iterator[SSEEvent]:
        return super().stream(model=model, timeout=timeout, **parameters)

    def stream_responses(
        self,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> Iterator[SSEEvent]:
        payload = _build_responses_payload(model, parameters, streaming=True)
        return self._stream_request(self.endpoint, payload, timeout)

    def upload_file(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
        expires_after: int,
        timeout: float | None = None,
    ) -> str:
        return _files.upload_sync(
            self,
            content=content,
            filename=filename,
            content_type=content_type,
            expires_after=expires_after,
            timeout=timeout,
        )

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    def _stream_request(
        self,
        url: str,
        payload: dict[str, Any],
        timeout: float | None = None,
    ) -> Iterator[SSEEvent]:
        """Bind the request now and leave source creation to the shared iterator."""
        request = self._request_view(url, payload, timeout)
        bound_client = request.client
        bound_client._sync_transport = _CloseableSyncTransport(
            request.stream_factory,
        )
        return _CloseableSyncStream(
            OpenAICompatibleSyncClient._stream_request(
                bound_client,
                request.url,
                request.payload,
                request.timeout,
            ),
        )

    def _request_view(
        self,
        url: str,
        payload: dict[str, Any],
        timeout: float | None,
    ) -> _XAIRequestView:
        """Capture the native call and deep request data at stream creation."""
        bound_client = copy(self)
        request = deepcopy(payload)
        stream_factory = self._sync_transport.post_sse
        headers = dict(bound_client._headers())
        http_error_handler = bound_client._handle_http_error
        stream_error_handler = bound_client._handle_stream_error
        bound_client._headers = lambda: dict(headers)
        bound_client._handle_http_error = http_error_handler
        bound_client._handle_stream_error = stream_error_handler
        return _XAIRequestView(
            client=bound_client,
            url=url,
            payload=request,
            timeout=timeout,
            stream_factory=stream_factory,
        )

    def _handle_http_error(self, error: Any) -> None:
        status_code, error_type, detail = self._http_error_details(error)
        self._raise_mapped_error(
            status_code=status_code,
            error_type=error_type,
            detail=detail,
        )

    def _handle_stream_error(self, event: SSEEvent) -> None:
        payload = event.data if isinstance(event.data, Mapping) else {}
        response = payload.get("response")
        nested = response.get("error") if isinstance(response, Mapping) else None
        candidate = payload.get("error")
        if isinstance(nested, Mapping):
            error_data = nested
        elif isinstance(candidate, Mapping):
            error_data = candidate
        else:
            error_data = payload

        raw_type = error_data.get("type") or error_data.get("code")
        if error_data is payload and raw_type == "response.failed":
            raw_type = error_data.get("code")
        raw_detail = error_data.get("message") or error_data.get("detail")
        if not raw_detail and isinstance(candidate, str):
            raw_detail = candidate
        if isinstance(raw_detail, str) and raw_detail:
            try:
                formatted_detail = self._format_diagnostic(raw_detail)
            except Exception:
                formatted_detail = None
            if isinstance(formatted_detail, str) and formatted_detail:
                raw_detail = formatted_detail
            else:
                raw_detail = "xAI Responses stream failed"
            if self.api_key:
                raw_detail = raw_detail.replace(self.api_key, "[REDACTED]")
        else:
            raw_detail = "xAI Responses stream failed"
        self._raise_mapped_error(
            status_code=None,
            error_type=str(raw_type) if isinstance(raw_type, str) else None,
            detail=raw_detail,
        )

    @staticmethod
    def _http_error_details(
        error: Any,
    ) -> tuple[int | None, str | None, str]:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)
        payload: Mapping[str, Any] = {}
        if response is not None:
            try:
                candidate = response.json()
                if isinstance(candidate, Mapping):
                    payload = candidate
            except Exception:
                pass

        error_data = payload.get("error")
        if isinstance(error_data, Mapping):
            error_type = error_data.get("type") or error_data.get("code")
            detail = error_data.get("message") or error_data.get("detail")
        else:
            error_type = payload.get("type") or payload.get("code")
            detail = payload.get("message") or error_data

        return (
            status_code if isinstance(status_code, int) else None,
            str(error_type) if error_type else None,
            str(detail) if detail else str(error),
        )

    @staticmethod
    def _raise_mapped_error(
        *,
        status_code: int | None,
        error_type: str | None,
        detail: str,
    ) -> None:
        normalized_type = (error_type or "").lower()
        normalized_detail = detail.lower()
        if status_code in {401, 403} or normalized_type in {
            "authentication_error",
            "authorization_error",
            "invalid_api_key",
            "permission_denied",
        } or any(
            marker in normalized_detail
            for marker in (
                "api key",
                "api_key",
                "authentication",
                "authorization",
                "unauthorized",
                "invalid credentials",
            )
        ):
            raise LLMAPIAuthorizationError(detail=detail)
        if status_code == 429 or normalized_type in {
            "rate_limit_error",
            "rate_limit_exceeded",
        }:
            raise LLMAPIRateLimitError(detail=detail)
        if normalized_type in {
            "context_length_exceeded",
            "input_too_long",
            "max_output_tokens_exceeded",
        }:
            raise LLMAPITokenLimitError(detail=detail)
        if normalized_type in {"insufficient_quota", "usage_limit_exceeded"}:
            raise LLMAPIUsageLimitError(detail=detail)
        if status_code in {408, 504} or normalized_type in {
            "timeout",
            "timeout_error",
        }:
            raise LLMAPITimeoutError(detail=detail)
        if normalized_type in {"server_error", "internal_error", "overloaded_error"} or (
            status_code is not None and 500 <= status_code < 600
        ):
            raise LLMAPIServerError(detail=detail)
        raise LLMAPIClientError(detail=detail)


@dataclass(repr=False)
class _XAIRequestView:
    client: Any = field(repr=False)
    url: str
    payload: dict[str, Any] = field(repr=False)
    timeout: float | None
    stream_factory: Any = field(repr=False)


class _CloseableSyncTransport:
    """Adapt source cleanup while leaving request execution to the shared client."""

    def __init__(self, stream_factory: Any) -> None:
        self._stream_factory = stream_factory

    def post_sse(self, request: TransportRequest, **kwargs: Any) -> Any:
        source = self._stream_factory(request, **kwargs)
        return _CloseableSSEIterator(source)


class _CloseableSSEIterator:
    """Supply close-once cleanup without masking a primary stream failure."""

    def __init__(self, source: Any) -> None:
        self._source = source
        self._iterator = None
        self._closed = False

    def __iter__(self) -> Any:
        self._iterator = iter(self._source)
        return self

    def __next__(self) -> SSEEvent:
        return next(self._iterator)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._source, "close", None)
        if not callable(close):
            close = getattr(self._iterator, "close", None)
        if not callable(close):
            return
        active_type = sys.exc_info()[0]
        active_error = active_type is not None and not issubclass(
            active_type,
            GeneratorExit,
        )
        try:
            close()
        except BaseException:
            if not active_error:
                raise


class _CloseableSyncStream:
    """Keep caller-error precedence when delegating close to the Core stream."""

    def __init__(self, stream: Iterator[SSEEvent]) -> None:
        self._stream = stream
        self._closed = False

    def __iter__(self) -> _CloseableSyncStream:
        return self

    def __next__(self) -> SSEEvent:
        try:
            return next(self._stream)
        except StopIteration:
            self._closed = True
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        active_error = sys.exc_info()[0] is not None
        try:
            self._stream.close()
        except BaseException:
            if not active_error:
                raise


@dataclass
class _NativeFieldLayout:
    api_key: str
    transport: str = "requests"
    endpoint: str = _XAI_RESPONSES_URL
    _sync_transport: SyncTransport = field(init=False, repr=False, compare=False)


def _native_init(
    self: XAIResponsesSyncClient,
    api_key: str,
    transport: str = "requests",
    endpoint: str = _XAI_RESPONSES_URL,
) -> None:
    self.api_key = api_key
    self.endpoint = endpoint
    self.transport = transport
    self.__post_init__()


# Preserve xAI's positional constructor and dataclass layout when subclassing Core.
XAIResponsesSyncClient.__init__ = _native_init
XAIResponsesSyncClient.__dataclass_fields__ = {
    item.name: item for item in fields(_NativeFieldLayout)
}
XAIResponsesSyncClient.endpoint = _XAI_RESPONSES_URL
XAIResponsesSyncClient.__match_args__ = ("api_key", "transport", "endpoint")
XAIResponsesSyncClient.__repr__ = object.__repr__

__all__ = ["XAIResponsesSyncClient"]
