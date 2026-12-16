from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field, fields
import sys
from typing import Any, Callable, Iterator, Mapping, Optional

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_diagnostics import error_fields, safe_provider_error
from llm_api_adapter.llms.error_mapping import ErrorRules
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
from .streaming import _BoundNativeStreamEvent, close_sync_event_source


_XAI_RESPONSES_URL = "https://api.x.ai/v1/responses"


def _freeze_stream_client(client: Any) -> None:
    """Bind xAI stream headers and error handlers to the prepared client."""
    headers = dict(client._headers())
    client._xai_bound_request_key = client._api_key_from_headers(headers)
    client._xai_bound_display_key = client.api_key
    diagnostic_receiver = copy(client)
    client._xai_bound_diagnostic_formatter = diagnostic_receiver._format_diagnostic
    http_error_handler = client._handle_http_error
    stream_error_handler = client._handle_stream_error
    client._headers = lambda: dict(headers)
    client._handle_http_error = http_error_handler
    client._handle_stream_error = stream_error_handler


@dataclass(frozen=True, repr=False)
class _PreparedResponsesRequest:
    """Provider parameters and document inputs for one request."""

    parameters: dict[str, Any]
    normalized_messages: Messages
    document_uploads: tuple[DocumentPart, ...]
    document_slots: tuple[_documents._PDFSlot, ...]


def _stream_parameters(prepared, parameters):
    request = dict(parameters)
    request.update(prepared.parameters)
    request.pop("reasoning_effort", None)
    if "max_tokens" in request:
        request["max_output_tokens"] = request.pop("max_tokens")
    return request


def _prepare_responses_request(normalized_messages: Messages):
    instructions = normalized_messages.to_openai_responses_instructions()
    document_slots = _documents._prepare_pdf_slots(normalized_messages)
    return _PreparedResponsesRequest(
        parameters={"instructions": instructions} if instructions is not None else {},
        normalized_messages=normalized_messages,
        document_uploads=tuple(slot.document for slot in document_slots),
        document_slots=document_slots,
    )


@dataclass(repr=False)
class _XAISyncRequestBinding(LLMClientBase):
    client: Any = field(repr=False)
    create: Any = field(repr=False)
    upload_file: Any = field(repr=False)
    serialize_input: Callable[..., list[dict[str, Any]]] = field(repr=False)
    stream_source: Any = field(repr=False)

    _generate = OpenAICompatibleSyncClient._generate
    _generate_stream = OpenAICompatibleSyncClient._generate_stream

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    def complete(
        self,
        *,
        model: str,
        timeout: Optional[float],
        normalized_messages: Messages,
        **parameters: Any,
    ):
        prepared = _prepare_responses_request(normalized_messages)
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

    def stream(
        self,
        *,
        model: str,
        timeout: Optional[float] = None,
        normalized_messages: Messages,
        **parameters: Any,
    ) -> Iterator[_BoundNativeStreamEvent]:
        prepared = _prepare_responses_request(normalized_messages)

        def events() -> Iterator[_BoundNativeStreamEvent]:
            source = None
            try:
                request = _stream_parameters(prepared, parameters)
                uploaded_ids = _documents._upload_pdf_slots(
                    prepared.document_uploads,
                    self.upload_file,
                    timeout,
                )
                materialized = _documents._materialize_responses_parameters(
                    request,
                    prepared.normalized_messages,
                    prepared.document_slots,
                    uploaded_ids,
                    self.serialize_input,
                )
                _freeze_stream_client(self.client)
                source = self.stream_source(
                    model=model,
                    timeout=timeout,
                    **materialized,
                )
                for event in source:
                    yield _BoundNativeStreamEvent(
                        event,
                        self.client._handle_stream_error,
                    )
            except BaseException:
                close_sync_event_source(source, suppress=True)
                raise
            else:
                close_sync_event_source(source, suppress=False)

        return events()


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

    @classmethod
    def _create_native_client(
        cls,
        api_key: str,
        transport: str = "requests",
        endpoint: str = _XAI_RESPONSES_URL,
    ) -> XAIResponsesSyncClient:
        """Create the reusable native client and its patchable transport."""
        return cls(api_key=api_key, transport=transport, endpoint=endpoint)

    @classmethod
    def _create_sync_client(cls, client, serialize_input, *, error_rules=None):
        bound_client = copy(client)
        if error_rules is not None:
            bound_client.error_rules = error_rules
        return _XAISyncRequestBinding(
            client=bound_client,
            create=bound_client.create,
            upload_file=bound_client.upload_file,
            serialize_input=serialize_input,
            stream_source=bound_client.stream,
        )

    @staticmethod
    def _handle_stream_error_with_policy(
        client: XAIResponsesSyncClient,
        event: SSEEvent,
        error_rules: ErrorRules,
    ) -> None:
        """Apply an adapter policy to a standalone event without mutating client state."""
        bound_client = copy(client)
        bound_client.error_rules = error_rules
        return bound_client._handle_stream_error(event)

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
        bound_client = copy(self)
        request_payload = deepcopy(payload)
        stream_factory = self._sync_transport.post_sse
        _freeze_stream_client(bound_client)
        bound_client._sync_transport = _CloseableSyncTransport(
            stream_factory,
        )
        return _CloseableSyncStream(
            OpenAICompatibleSyncClient._stream_request(
                bound_client,
                url,
                request_payload,
                timeout,
            ),
        )

    def _handle_http_error(self, error: Any) -> None:
        status_code, code, received_type, effective_type, raw_detail = (
            XAIResponsesSyncClient._http_error_fields(error)
        )
        api_key = self._api_key_from_http_error(error)
        self._raise_mapped_error(
            status_code=status_code,
            error_type=effective_type,
            detail=raw_detail,
            code=code,
            received_type=received_type,
            api_key=api_key,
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

        code, received_type, raw_message = error_fields(error_data)
        raw_type = received_type or code
        if error_data is payload and raw_type == "response.failed":
            raw_type = code
            received_type = None
        raw_detail = raw_message or error_data.get("detail")
        if not raw_detail and isinstance(candidate, str):
            raw_detail = candidate
        if isinstance(raw_detail, str) and raw_detail:
            formatter = getattr(
                self,
                "_xai_bound_diagnostic_formatter",
                self._format_diagnostic,
            )
            try:
                formatted_detail = (
                    formatter(raw_detail) if formatter is not None else raw_detail
                )
            except Exception:
                formatted_detail = None
            if isinstance(formatted_detail, str) and formatted_detail:
                detail = formatted_detail
            else:
                detail = "xAI Responses stream failed"
            display_key = getattr(self, "_xai_bound_display_key", self.api_key)
            if display_key:
                detail = detail.replace(display_key, "[REDACTED]")
        else:
            detail = "xAI Responses stream failed"
        effective_type = raw_type if isinstance(raw_type, str) else None
        self._raise_mapped_error(
            status_code=None,
            error_type=effective_type,
            detail=detail,
            code=code,
            received_type=received_type,
            api_key=getattr(self, "_xai_bound_request_key", self.api_key),
        )

    @staticmethod
    def _http_error_fields(
        error: Any,
    ) -> tuple[int | None, Any, Any, str | None, str]:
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
            code, received_type, raw_message = error_fields(error_data)
            raw_type = received_type or code
            detail = raw_message or error_data.get("detail")
        else:
            code, received_type, raw_message = error_fields(payload)
            raw_type = received_type or code
            detail = raw_message or error_data

        effective_type = str(raw_type) if raw_type else None

        return (
            status_code if isinstance(status_code, int) else None,
            code,
            received_type,
            effective_type,
            str(detail) if detail else str(error),
        )

    def _raise_mapped_error(
        self,
        *,
        status_code: int | None,
        error_type: str | None,
        detail: str,
        code: Any = None,
        received_type: Any = None,
        api_key: str | None = None,
    ) -> None:
        bound_request_key = getattr(self, "_xai_bound_request_key", None)
        display_key = getattr(self, "_xai_bound_display_key", self.api_key)
        effective_key = self.api_key if api_key is None else api_key
        diagnostic_formatter = getattr(
            self,
            "_xai_bound_diagnostic_formatter",
            self._format_diagnostic,
        )
        diagnostics = safe_provider_error(
            http_status=status_code,
            code=code,
            error_type=received_type,
            api_key=effective_key,
            formatter=diagnostic_formatter,
        )
        for known_key in (self.api_key, display_key, bound_request_key):
            if (
                not isinstance(known_key, str)
                or not known_key
                or known_key == effective_key
            ):
                continue
            diagnostics = safe_provider_error(
                http_status=diagnostics.http_status,
                code=diagnostics.code,
                error_type=diagnostics.error_type,
                api_key=known_key,
            )
        selected = self.error_rules.select(
            http_status=status_code,
            code=code if isinstance(code, (str, int)) and not isinstance(code, bool) else None,
            error_type=received_type if isinstance(received_type, str) else None,
            built_in_error_type=error_type.lower() if error_type else None,
            matching_message=detail.lower(),
            detail=detail,
            provider_error=diagnostics,
        )
        raise selected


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
