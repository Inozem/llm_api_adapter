"""Synchronous DeepSeek Responses client. The ``DeepSeekSyncClient`` alias remains available."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping

from llm_api_adapter.errors.llm_api_error import (
    LLMAPIError,
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
)
from llm_api_adapter.llms.transports import (
    JSONResponse,
    SSEEvent,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
    raise_default_http_error,
)
from ..files import (
    DEEPSEEK_BASE_URL,
    FILE_UPLOAD_FAILURE as _FILE_UPLOAD_FAILURE,
    upload_pdf_sync,
)


DEEPSEEK_RESPONSES_URL = f"{DEEPSEEK_BASE_URL}/responses"


class _DeepSeekSyncRequestBinding(LLMClientBase):
    """Adapt completed and streaming dispatch to DeepSeek's native client."""

    def __init__(
        self,
        client: "DeepSeekResponsesSyncClient",
        *,
        on_completed_dispatch: Callable[[], None],
        redact_pdf_error: Callable[[LLMAPIError], LLMAPIError | None],
    ) -> None:
        self._client = client
        self._on_completed_dispatch = on_completed_dispatch
        self._redact_pdf_error = redact_pdf_error

    _generate = OpenAICompatibleSyncClient._generate
    _generate_stream = OpenAICompatibleSyncClient._generate_stream

    @staticmethod
    def _should_use_responses_api(model: str) -> bool:
        del model
        return True

    def complete(self, model: str, timeout: float | None = None, **parameters: Any):
        self._on_completed_dispatch()
        try:
            return self._client.create(model=model, timeout=timeout, **parameters)
        except LLMAPIError as error:
            redacted = self._redact_pdf_error(error)
            if redacted is not None:
                raise redacted from None
            raise

    def stream(self, model: str, timeout: float | None = None, **parameters: Any):
        return self._client.stream(model=model, timeout=timeout, **parameters)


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
        redact_pdf_error: Callable[[LLMAPIError], LLMAPIError | None],
    ) -> _DeepSeekSyncRequestBinding:
        return _DeepSeekSyncRequestBinding(
            client,
            on_completed_dispatch=on_completed_dispatch,
            redact_pdf_error=redact_pdf_error,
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
        events = _CloseableSSEIterator(
            self._sync_transport.post_sse(
                request,
                http_error_handler=self._handle_http_error,
                stream_error_handler=self._handle_stream_error,
            ),
        )
        view = self._request_view(request, events)
        return _CloseableSyncStream(
            view._stream_request(request.url, request.payload, request.timeout),
            events,
        )

    def _upload_pdf(self, content: bytes, timeout: float | None = None) -> str:
        """Upload one PDF and return its private provider receipt."""
        return upload_pdf_sync(
            content,
            api_key=self.api_key,
            transport=self._sync_transport,
            timeout=timeout,
            http_error_handler=self._handle_file_upload_http_error,
        )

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

    def _request_view(
        self,
        request: TransportRequest,
        events: _CloseableSSEIterator,
    ) -> "_DeepSeekRequestView":
        return _DeepSeekRequestView(self, request, events)

    @staticmethod
    def _handle_file_upload_http_error(error: Any) -> None:
        status_code, error_type, detail = DeepSeekResponsesSyncClient._http_error_details(error)
        DeepSeekResponsesSyncClient._raise_mapped_error(
            status_code=status_code,
            error_type=error_type,
            detail=detail,
            public_detail=_FILE_UPLOAD_FAILURE,
        )

    @staticmethod
    def _is_failed_stream_event(event: SSEEvent) -> bool:
        """Leave DeepSeek's semantic response.failed event to native parsing."""
        del event
        return False

    @classmethod
    def _handle_http_error(cls, error: Any) -> None:
        status_code, error_type, detail = cls._http_error_details(error)
        cls._raise_mapped_error(
            status_code=status_code,
            error_type=error_type,
            detail=detail,
        )

    @staticmethod
    def _http_error_details(
        error: Any,
    ) -> tuple[int | None, str | None, str]:
        """Extract status, provider code, and useful detail from an HTTP error."""
        response = getattr(error, "response", None)
        raw_status = getattr(response, "status_code", None)
        status_code = (
            raw_status
            if isinstance(raw_status, int) and not isinstance(raw_status, bool)
            else None
        )

        payload: Mapping[str, Any] = {}
        if response is not None:
            try:
                candidate = response.json()
                if isinstance(candidate, Mapping):
                    payload = candidate
            except Exception:
                payload = {}

        error_data = payload.get("error")
        if isinstance(error_data, Mapping):
            raw_type = error_data.get("type") or error_data.get("code")
            raw_detail = (
                error_data.get("message")
                or error_data.get("detail")
                or error_data.get("error")
            )
        else:
            raw_type = payload.get("type") or payload.get("code")
            raw_detail = (
                payload.get("message")
                or payload.get("detail")
                or error_data
            )

        if not raw_detail and response is not None:
            raw_detail = getattr(response, "text", None)
        detail = str(raw_detail) if raw_detail else str(error)
        return (
            status_code,
            str(raw_type) if raw_type else None,
            detail,
        )

    @classmethod
    def _handle_stream_error(cls, event: SSEEvent) -> None:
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
        raw_type = error_data.get("type") or error_data.get("code")
        raw_detail = error_data.get("message") or error_data.get("detail")
        detail = (
            str(raw_detail)
            if raw_detail
            else "DeepSeek Responses stream failed"
        )
        cls._raise_mapped_error(
            status_code=None,
            error_type=str(raw_type) if raw_type else None,
            detail=detail,
        )

    @staticmethod
    def _raise_mapped_error(
        *,
        status_code: int | None,
        error_type: str | None,
        detail: str,
        public_detail: str | None = None,
    ) -> None:
        """Map documented DeepSeek failures without introducing retries."""
        normalized_type = (error_type or "").strip().lower()
        normalized_detail = detail.strip().lower()
        safe_detail = public_detail if public_detail is not None else detail

        if status_code in {401, 403} or normalized_type in {
            "authentication_error",
            "authorization_error",
            "invalid_api_key",
            "invalid_authentication_error",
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
            raise LLMAPIAuthorizationError(detail=safe_detail)

        if status_code == 429 or normalized_type in {
            "rate_limit_error",
            "rate_limit_exceeded",
            "rate_limit_reached",
        }:
            raise LLMAPIRateLimitError(detail=safe_detail)

        if status_code == 402 or normalized_type in {
            "insufficient_balance",
            "insufficient_quota",
            "quota_exceeded",
            "usage_limit_exceeded",
        } or "insufficient balance" in normalized_detail:
            raise LLMAPIUsageLimitError(detail=safe_detail)

        if normalized_type in {
            "context_length_exceeded",
            "input_too_long",
            "max_tokens_exceeded",
            "max_output_tokens_exceeded",
        }:
            raise LLMAPITokenLimitError(detail=safe_detail)

        if status_code in {408, 504} or normalized_type in {
            "timeout",
            "timeout_error",
        }:
            raise LLMAPITimeoutError(detail=safe_detail)

        raise_default_http_error(status_code=status_code, detail=safe_detail)


class _DeepSeekRequestView(DeepSeekResponsesSyncClient):
    """Per-request native view that supplies a captured request to Core."""

    def __init__(
        self,
        client: DeepSeekResponsesSyncClient,
        request: TransportRequest,
        events: "_CloseableSSEIterator",
    ) -> None:
        self.api_key = client.api_key
        self.transport = client.transport
        self.endpoint = request.url
        self._api_variant_override = "responses"
        self._diagnostic_formatter = client._diagnostic_formatter
        self._sync_transport = _CloseableSyncTransport(events)
        self._request = request

    def _headers(self) -> dict[str, str]:
        return self._request.headers_dict()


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
    ) -> None:
        self._events = events
        self._source = source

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
