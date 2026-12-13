"""Synchronous transport calls for Mistral's official API."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from copy import copy, deepcopy
from typing import Any, Optional, TypeVar

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_diagnostics import error_fields, safe_provider_error
from llm_api_adapter.llms.error_mapping import ErrorRules
from llm_api_adapter.llm_registry.llm_registry import (
    CategoricalReasoningCapability,
    ModelSpec,
)
from llm_api_adapter.llm_registry.reasoning import resolve_reasoning_level
from llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
    _prepare_compatible_responses_payload,
)
from llm_api_adapter.llms.transports import (
    HTTPErrorHandler,
    JSONResponse,
    MultipartForm,
    SSEEvent,
    StreamErrorHandler,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
)

from .. import ocr as mistral_ocr
from ..registry import _get_model_spec

MISTRAL_RESPONSES_URL = "https://api.mistral.ai/v1/responses"
MISTRAL_OCR_URL = mistral_ocr.MISTRAL_OCR_URL

_MistralClientT = TypeVar("_MistralClientT", bound="MistralSyncClient")
_REQUEST_ERROR_CONTEXT: ContextVar[
    tuple[str, Callable[[object], str] | None, ErrorRules] | None
] = ContextVar("mistral_request_error_context", default=None)


@contextmanager
def _request_error_context(
    api_key: str,
    formatter: Callable[[object], str] | None,
    error_rules: ErrorRules,
) -> Iterator[None]:
    """Bind request-local credential and disclosure policy during error handling."""
    token: Token[tuple[str, Callable[[object], str] | None, ErrorRules] | None] = (
        _REQUEST_ERROR_CONTEXT.set((api_key, formatter, error_rules))
    )
    try:
        yield
    finally:
        _REQUEST_ERROR_CONTEXT.reset(token)


def _configure_mistral_client(
    client: _MistralClientT,
    api_key: str,
    endpoint: str,
    http_error_handler: Optional[HTTPErrorHandler],
    stream_error_handler: Optional[StreamErrorHandler],
    error_rules: ErrorRules,
) -> _MistralClientT:
    """Bind request-local native settings to a shallow client copy."""
    prepared = copy(client)
    prepared.api_key = api_key
    prepared.endpoint = endpoint
    prepared._api_variant_override = "responses"
    prepared._adapter_http_error_handler = http_error_handler
    prepared._adapter_stream_error_handler = stream_error_handler
    prepared.error_rules = error_rules
    return prepared


class MistralSyncClient(OpenAICompatibleSyncClient):
    """Use inherited compatible execution with Mistral-owned request policy."""

    def __init__(self, transport: SyncTransport) -> None:
        """Preserve the historical transport-object constructor without creating
        a second default transport through the parent initializer.
        """
        self.api_key = ""
        self.endpoint = MISTRAL_RESPONSES_URL
        self.transport = transport
        self._api_variant_override = "responses"
        self._diagnostic_formatter = None
        self._adapter_http_error_handler: Optional[HTTPErrorHandler] = None
        self._adapter_stream_error_handler: Optional[StreamErrorHandler] = None

    @classmethod
    def _create_native_client(cls, transport: str) -> MistralSyncClient:
        """Create the reusable native client without request credentials."""
        return cls(create_sync_transport(transport))

    @classmethod
    def _create_sync_client(
        cls,
        client: MistralSyncClient,
        api_key: str,
        endpoint: str,
        http_error_handler: Optional[HTTPErrorHandler] = None,
        stream_error_handler: Optional[StreamErrorHandler] = None,
        *,
        error_rules: ErrorRules = LLMClientBase.error_rules,
    ) -> MistralSyncClient:
        """Return a shallow request-local client with native request policy."""
        return _configure_mistral_client(
            client,
            api_key,
            endpoint,
            http_error_handler,
            stream_error_handler,
            error_rules,
        )

    @property
    def transport(self) -> SyncTransport:
        """Expose the original transport-object compatibility attribute."""
        return self._sync_transport

    @transport.setter
    def transport(self, transport: SyncTransport) -> None:
        self._sync_transport = transport

    def chat(
        self,
        *,
        endpoint: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout_s: Optional[float],
        http_error_handler: Callable[[Any], None],
    ) -> dict[str, Any]:
        """Submit the supplied full URL and raw payload through Core JSON I/O."""
        return self._post_json(
            endpoint,
            headers,
            payload,
            timeout_s,
            http_error_handler,
            "Mistral returned a non-object response",
        )

    def responses(
        self, model: str, timeout: float | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Submit native Responses payloads to a complete resource URL."""
        endpoint = kwargs.pop("endpoint", self.endpoint)
        headers = kwargs.pop("headers", self._headers())
        http_error_handler = kwargs.pop(
            "http_error_handler",
            self._adapter_http_error_handler or self._handle_http_error,
        )
        payload = self._prepare_responses_payload_for_model(model, kwargs)
        return self.chat(
            endpoint=endpoint,
            headers=headers,
            payload=payload,
            timeout_s=timeout,
            http_error_handler=http_error_handler,
        )

    def stream_chat(
        self,
        *,
        endpoint: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout_s: Optional[float],
        http_error_handler: Callable[[Any], None],
        stream_error_handler: Callable[[SSEEvent], None],
    ) -> Iterator[SSEEvent]:
        """Return a lazy stream driven by Core's inherited SSE runner."""
        view = self._request_view(headers, http_error_handler, stream_error_handler)
        return view._stream_request(endpoint, deepcopy(payload), timeout_s)

    def stream_responses(
        self, model: str, timeout: float | None = None, **kwargs: Any
    ) -> Iterator[SSEEvent]:
        """Stream native Responses events from the supplied full resource URL."""
        endpoint = kwargs.pop("endpoint", self.endpoint)
        headers = kwargs.pop("headers", self._headers())
        http_error_handler = kwargs.pop(
            "http_error_handler",
            self._adapter_http_error_handler or self._handle_http_error,
        )
        stream_error_handler = kwargs.pop(
            "stream_error_handler",
            self._adapter_stream_error_handler or self._handle_stream_error,
        )
        payload = self._prepare_responses_payload_for_model(model, kwargs)
        payload["stream"] = True
        return self.stream_chat(
            endpoint=endpoint,
            headers=headers,
            payload=payload,
            timeout_s=timeout,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
        )

    def ocr(
        self,
        *,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout_s: Optional[float],
        http_error_handler: Callable[[Any], None],
    ) -> dict[str, Any]:
        """Delegate the supported OCR entry point to its provider module."""
        return mistral_ocr.post_payload(
            self, headers, payload, timeout_s, http_error_handler
        )

    def _prepare_responses_payload_for_model(
        self, model: str, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """Reuse shared stateless conversion, restoring native wire differences."""
        model_spec = _model_spec(model)
        native_kwargs = dict(kwargs)
        if isinstance(native_kwargs.get("input"), list):
            native_kwargs["input"] = deepcopy(native_kwargs["input"])
        for key in ("previous_response", "json_schema", "response_model"):
            native_kwargs.pop(key, None)
        payload = _prepare_compatible_responses_payload(model, native_kwargs)
        provider_model = model_spec.provider_model if model_spec else None
        payload["model"] = provider_model or model

        # Native Mistral transmits its numeric sampling defaults explicitly.
        for key in ("temperature", "top_p"):
            if key in kwargs:
                payload[key] = kwargs[key]

        effort = _native_reasoning_effort(model_spec, kwargs)
        if effort is not None:
            payload["reasoning"] = {"effort": effort}
        _add_native_image_detail(payload)
        return payload

    def _should_use_responses_api(self, model: str) -> bool:
        """Select Responses for native Mistral generation."""
        return True

    def _request_view(
        self,
        headers: Mapping[str, str],
        http_error_handler: Optional[HTTPErrorHandler] = None,
        stream_error_handler: Optional[StreamErrorHandler] = None,
    ) -> _MistralRequestView:
        """Snapshot request state into a per-call native subclass view."""
        return _MistralRequestView(
            transport=self._sync_transport,
            headers=headers,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
            error_rules=self.error_rules,
        )

    def _post_json(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout_s: Optional[float],
        http_error_handler: HTTPErrorHandler,
        malformed_detail: str,
    ) -> dict[str, Any]:
        """Use the inherited JSON runner and validate the returned envelope."""
        view = self._request_view(headers, http_error_handler)
        response: JSONResponse = view._send_request(url, payload, timeout_s)
        response_data = response.json()
        if not isinstance(response_data, dict):
            raise LLMAPIClientError(detail=malformed_detail)
        return response_data

    def _handle_http_error(self, http_error: Any) -> None:
        """Map default Mistral HTTP errors through the native error hierarchy."""
        response = getattr(http_error, "response", None)
        raw_status = getattr(response, "status_code", None)
        status_code = raw_status if isinstance(raw_status, int) else None
        payload: Mapping[str, Any] = {}
        if response is not None:
            try:
                candidate = response.json()
                if isinstance(candidate, Mapping):
                    payload = candidate
            except Exception:
                pass
        error_data = payload.get("error", payload)
        if not isinstance(error_data, Mapping):
            error_data = {}
        code, received_type, message = error_fields(error_data)
        raw_type = received_type or code
        raw_detail = message or str(http_error)
        self._raise_mapped_error(
            status_code=status_code,
            error_type=raw_type if isinstance(raw_type, str) else None,
            detail=str(raw_detail),
            code=code,
            received_type=received_type,
            api_key=self.api_key,
            formatter=self._diagnostic_formatter,
            error_rules=self.error_rules,
        )

    def _handle_stream_error(self, event: SSEEvent) -> None:
        """Map default Mistral Responses error events."""
        payload = event.data if isinstance(event.data, Mapping) else {}
        response = payload.get("response")
        response_error = (
            response.get("error") if isinstance(response, Mapping) else None
        )
        error = response_error if isinstance(response_error, Mapping) else payload.get(
            "error", payload
        )
        if not isinstance(error, Mapping):
            error = payload
        code, received_type, raw_detail = error_fields(error)
        raw_type = received_type or code
        if not isinstance(raw_detail, str) or not raw_detail.strip():
            raw_detail = (
                raw_type
                if isinstance(raw_type, str) and raw_type
                else "Mistral stream request failed"
            )
        self._raise_mapped_error(
            status_code=None,
            error_type=raw_type if isinstance(raw_type, str) else None,
            detail=raw_detail,
            code=code,
            received_type=received_type,
            api_key=self.api_key,
            formatter=self._diagnostic_formatter,
            error_rules=self.error_rules,
        )

    @staticmethod
    def _raise_mapped_error(
        status_code: Optional[int],
        error_type: Optional[str],
        detail: str,
        *,
        code: Any = None,
        received_type: Any = None,
        api_key: str | None = None,
        formatter: Callable[[object], str] | None = None,
        error_rules: ErrorRules | None = None,
    ) -> None:
        match_type = error_type.lower() if isinstance(error_type, str) else None
        request_context = _REQUEST_ERROR_CONTEXT.get()
        request_api_key = (
            request_context[0]
            if request_context is not None
            else api_key or ""
        )
        request_formatter = (
            request_context[1]
            if request_context is not None and request_context[1] is not None
            else formatter
        )
        request_rules = (
            request_context[2]
            if request_context is not None
            else error_rules or LLMClientBase.error_rules
        )
        diagnostics = safe_provider_error(
            http_status=status_code,
            code=code,
            error_type=received_type,
            api_key=request_api_key,
            formatter=request_formatter,
        )
        raise request_rules.select(
            http_status=status_code,
            code=(
                code
                if isinstance(code, (str, int)) and not isinstance(code, bool)
                else None
            ),
            error_type=received_type if isinstance(received_type, str) else None,
            built_in_error_type=match_type,
            matching_message=detail,
            detail=detail,
            provider_error=diagnostics,
        )


class _MistralRequestView(MistralSyncClient):
    """Isolated Mistral client view used for one inherited request operation."""

    _request_headers: dict[str, str]
    _request_http_error_handler: Optional[HTTPErrorHandler]
    _request_stream_error_handler: Optional[StreamErrorHandler]

    def __init__(
        self,
        *,
        transport: SyncTransport,
        headers: Mapping[str, str],
        http_error_handler: Optional[HTTPErrorHandler],
        stream_error_handler: Optional[StreamErrorHandler] = None,
        error_rules: ErrorRules = LLMClientBase.error_rules,
    ) -> None:
        super().__init__(_CloseableSyncTransport(transport))
        self._request_headers = dict(headers)
        self._request_http_error_handler = http_error_handler
        self._request_stream_error_handler = stream_error_handler
        self.error_rules = error_rules

    def _headers(self) -> dict[str, str]:
        return dict(self._request_headers)

    def _format_diagnostic(self, value: object) -> str:
        """Use the original native adapter's redaction for transport logs."""
        handler = self._request_http_error_handler
        owner = getattr(handler, "__self__", None)
        formatter = getattr(owner, "_format_diagnostic", None)
        if callable(formatter):
            return str(formatter(value))
        return str(super()._format_diagnostic(value))

    def _handle_http_error(self, http_error: Any) -> None:
        handler = self._request_http_error_handler
        error_handler = (
            handler if handler is not None else super()._handle_http_error
        )
        api_key = self._api_key_from_headers(self._request_headers)
        owner = getattr(handler, "__self__", None)
        formatter = getattr(owner, "_format_diagnostic", None)
        with _request_error_context(
            api_key,
            formatter if callable(formatter) else None,
            self.error_rules,
        ):
            error_handler(http_error)

    def _handle_stream_error(self, event: SSEEvent) -> None:
        handler = self._request_stream_error_handler
        error_handler = (
            handler if handler is not None else super()._handle_stream_error
        )
        api_key = self._api_key_from_headers(self._request_headers)
        owner = getattr(handler, "__self__", None)
        formatter = getattr(owner, "_format_diagnostic", None)
        with _request_error_context(
            api_key,
            formatter if callable(formatter) else None,
            self.error_rules,
        ):
            error_handler(event)


class _CloseableSSEIterator:
    """Add the close hook expected by Core without changing event iteration."""

    _events: Iterator[SSEEvent]

    def __init__(self, events: Iterator[SSEEvent]) -> None:
        self._events = events

    def __iter__(self) -> _CloseableSSEIterator:
        return self

    def __next__(self) -> SSEEvent:
        return next(self._events)

    def close(self) -> None:
        close = getattr(self._events, "close", None)
        if callable(close):
            close()


class _CloseableSyncTransport(SyncTransport):
    """Snapshot a transport and adapt only non-closeable SSE iterators."""

    _transport: SyncTransport

    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def post_json(
        self,
        request: TransportRequest,
        *,
        http_error_handler: HTTPErrorHandler | None = None,
    ) -> JSONResponse:
        return self._transport.post_json(
            request,
            http_error_handler=http_error_handler,
        )

    def post_multipart(
        self,
        request: TransportRequest,
        form: MultipartForm,
        *,
        http_error_handler: HTTPErrorHandler | None = None,
    ) -> JSONResponse:
        return self._transport.post_multipart(
            request,
            form,
            http_error_handler=http_error_handler,
        )

    def post_sse(
        self,
        request: TransportRequest,
        *,
        http_error_handler: HTTPErrorHandler | None = None,
        stream_error_handler: StreamErrorHandler | None = None,
    ) -> Iterator[SSEEvent]:
        events = self._transport.post_sse(
            request,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
        )
        if callable(getattr(events, "close", None)):
            return events
        return _CloseableSSEIterator(events)


def _model_spec(model: str) -> Optional[ModelSpec]:
    """Resolve one exact model from the package's reused typed catalogue."""
    return _get_model_spec(model)


def _native_reasoning_effort(
    model_spec: Optional[ModelSpec], kwargs: Mapping[str, Any]
) -> Optional[str]:
    """Resolve or preserve only an exact effort declared for this native model."""
    if model_spec is None or not isinstance(
        model_spec.reasoning_capability, CategoricalReasoningCapability
    ):
        return None
    allowed_values = model_spec.reasoning_capability.allowed_values

    reasoning_level = kwargs.get("reasoning_level")
    if isinstance(reasoning_level, (str, int)) and not isinstance(reasoning_level, bool):
        resolution = resolve_reasoning_level(model_spec, reasoning_level)
        value = resolution.provider_value
        return value if isinstance(value, str) and value in allowed_values else None

    raw_effort = kwargs.get("reasoning_effort")
    if isinstance(raw_effort, str) and raw_effort in allowed_values:
        return raw_effort

    raw_reasoning = kwargs.get("reasoning")
    if isinstance(raw_reasoning, Mapping):
        effort = raw_reasoning.get("effort")
        if isinstance(effort, str) and effort in allowed_values:
            return effort

    return allowed_values[0] if allowed_values else None


def _add_native_image_detail(payload: dict[str, Any]) -> None:
    """Add Mistral's default image detail to fresh Responses input items."""
    input_items = payload.get("input")
    if not isinstance(input_items, list):
        return
    for item in input_items:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_image":
                part.setdefault("detail", "auto")
