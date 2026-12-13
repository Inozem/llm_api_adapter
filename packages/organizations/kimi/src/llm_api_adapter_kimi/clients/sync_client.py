"""Synchronous client for Kimi's official Chat Completions endpoint."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_mapping import ErrorRules
from llm_api_adapter.llms.error_diagnostics import error_fields, safe_provider_error
from llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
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

KIMI_CHAT_COMPLETIONS_URL = "https://api.moonshot.ai/v1/chat/completions"
_REQUEST_API_KEY: ContextVar[str] = ContextVar("kimi_request_api_key", default="")
_REQUEST_ERROR_RULES: ContextVar[ErrorRules] = ContextVar(
    "kimi_request_error_rules", default=LLMClientBase.error_rules
)


@contextmanager
def _request_api_key_context(api_key: str) -> Iterator[None]:
    """Bind credentials only while one captured provider handler runs."""
    token: Token[str] = _REQUEST_API_KEY.set(api_key)
    try:
        yield
    finally:
        _REQUEST_API_KEY.reset(token)


@contextmanager
def _request_error_rules_context(error_rules: ErrorRules) -> Iterator[None]:
    token: Token[ErrorRules] = _REQUEST_ERROR_RULES.set(error_rules)
    try:
        yield
    finally:
        _REQUEST_ERROR_RULES.reset(token)


def _validated_response(response_data: Any) -> dict[str, Any]:
    if not isinstance(response_data, dict):
        raise LLMAPIClientError(
            detail="Kimi Chat Completions returned a non-object response",
        )
    return response_data


def _request_data(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Prepare Kimi's fixed native stream route and request payload."""
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    stream_payload["stream_options"] = {"include_usage": True}
    return KIMI_CHAT_COMPLETIONS_URL, copy.deepcopy(stream_payload)


class KimiSyncClient(OpenAICompatibleSyncClient):
    """Use Core's JSON/SSE runners while preserving Kimi's raw client API."""

    def __init__(self, transport: SyncTransport) -> None:
        """Use the injected transport without creating a second one."""
        self.api_key = ""
        self.endpoint = KIMI_CHAT_COMPLETIONS_URL
        self.transport = transport
        self._api_variant_override = None
        self._diagnostic_formatter = None

    @classmethod
    def _create_native_client(cls, transport: str) -> KimiSyncClient:
        """Create the reusable native client without binding request credentials."""
        return cls(create_sync_transport(transport))

    @classmethod
    def _create_sync_client(
        cls,
        native: KimiSyncClient,
        api_key: str,
        error_rules: ErrorRules = LLMClientBase.error_rules,
    ) -> KimiSyncClient:
        """Prepare one generation client with invocation-local credentials."""
        return _KimiSyncRequestBinding(native, api_key, error_rules)

    @staticmethod
    def _should_use_responses_api(model: str) -> bool:
        """Kimi uses Chat Completions for every supported model."""
        _ = model
        return False

    @property
    def transport(self) -> SyncTransport:
        """Expose the historical transport injection seam."""
        return self._sync_transport

    @transport.setter
    def transport(self, transport: SyncTransport) -> None:
        self._sync_transport = transport

    def chat(
        self,
        *,
        api_key: str,
        payload: dict[str, Any],
        timeout_s: float | None,
    ) -> dict[str, Any]:
        """Post one unchanged raw payload and validate its response envelope."""
        view = self._request_view(api_key)
        response: JSONResponse = view._send_request(
            KIMI_CHAT_COMPLETIONS_URL,
            payload,
            timeout_s,
        )
        response_data = response.json()
        return _validated_response(response_data)

    def stream(
        self,
        *,
        api_key: str,
        payload: dict[str, Any],
        timeout_s: float | None,
    ) -> Iterator[SSEEvent]:
        """Bind Kimi request data now and open HTTP when the iterator is read."""
        url, stream_payload = _request_data(payload)
        error_rules = _REQUEST_ERROR_RULES.get()

        def run() -> Iterator[SSEEvent]:
            with _request_error_rules_context(error_rules):
                view = self._request_view(api_key)
            yield from view._stream_request(
                url,
                stream_payload,
                timeout_s,
            )

        return run()

    def _request_view(self, api_key: str) -> _KimiRequestView:
        """Snapshot credentials and transport for one raw invocation."""
        return _KimiRequestView(
            transport=self._sync_transport,
            api_key=api_key,
            http_error_handler=self._handle_http_error,
            stream_error_handler=self._handle_stream_error,
            error_rules=_REQUEST_ERROR_RULES.get(),
        )

    @classmethod
    def _handle_http_error(cls, http_error: Any) -> None:
        response = getattr(http_error, "response", None)
        status_code = getattr(response, "status_code", None)
        detail = str(http_error)
        code: Any = None
        error_type: Any = None
        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            error = payload.get("error", payload)
            if isinstance(error, Mapping):
                code, error_type, raw_detail = error_fields(error)
                raw_detail = raw_detail or error.get("detail")
                if isinstance(raw_detail, str) and raw_detail:
                    detail = raw_detail
        cls._raise_mapped_error(
            status_code,
            error_type,
            detail,
            code=code,
        )

    @classmethod
    def _handle_stream_error(cls, event: SSEEvent) -> None:
        """Map a documented Kimi SSE error frame through the public hierarchy."""
        payload = event.data if isinstance(event.data, Mapping) else {}
        error = payload.get("error", payload)
        if not isinstance(error, Mapping):
            raise LLMAPIClientError(
                detail="Kimi Chat Completions returned an invalid SSE error event",
            )
        code, error_type, raw_detail = error_fields(error)
        raw_detail = raw_detail or error.get("detail")
        detail = (
            raw_detail
            if isinstance(raw_detail, str) and raw_detail
            else "Kimi Chat Completions returned an SSE error"
        )
        cls._raise_mapped_error(
            None,
            error_type,
            detail,
            code=code,
        )

    @staticmethod
    def _is_failed_stream_event(event: SSEEvent) -> bool:
        """Kimi handles native stream errors through its transport callback."""
        _ = event
        return False

    @staticmethod
    def _format_diagnostic(value: object) -> str:
        """Keep transport logs free of raw provider errors and request content."""
        return f"Kimi transport diagnostic ({type(value).__name__})"

    @classmethod
    def _raise_mapped_error(
        cls,
        status_code: int | None,
        error_type: Any,
        detail: str,
        *,
        code: Any = None,
    ) -> None:
        effective_type = error_type or code
        match_type = (
            effective_type.lower() if isinstance(effective_type, str) else None
        )
        diagnostics = safe_provider_error(
            http_status=status_code,
            code=code,
            error_type=error_type if isinstance(error_type, str) else None,
            api_key=_REQUEST_API_KEY.get(),
            formatter=cls._diagnostic_formatter,
        )
        selected = _REQUEST_ERROR_RULES.get().select(
            http_status=status_code,
            code=code if isinstance(code, (str, int)) and not isinstance(code, bool) else None,
            error_type=error_type if isinstance(error_type, str) else None,
            built_in_error_type=match_type,
            matching_message=detail,
            detail=detail,
            provider_error=diagnostics,
        )
        raise selected


class _KimiSyncRequestBinding(KimiSyncClient):
    """Adapter dispatch view inheriting Core's single-request generation methods."""

    _native: KimiSyncClient
    _api_key: str

    def __init__(
        self, native: KimiSyncClient, api_key: str, error_rules: ErrorRules
    ) -> None:
        super().__init__(native.transport)
        self._native = native
        self._api_key = api_key
        self.error_rules = error_rules

    def complete(self, model: str, timeout: float | None = None, **payload: Any) -> dict[str, Any]:
        payload.setdefault("model", model)
        with _request_error_rules_context(self.error_rules):
            return self._native.chat(
                api_key=self._api_key,
                payload=payload,
                timeout_s=timeout,
            )

    def stream(
        self,
        model: str,
        timeout: float | None = None,
        **payload: Any,
    ) -> Iterator[SSEEvent]:
        payload.setdefault("model", model)
        with _request_error_rules_context(self.error_rules):
            return self._native.stream(
                api_key=self._api_key,
                payload=payload,
                timeout_s=timeout,
            )


class _KimiRequestView(KimiSyncClient):
    """Compatible request view with invocation-local credentials and handlers."""

    _request_http_error_handler: HTTPErrorHandler
    _request_stream_error_handler: StreamErrorHandler
    _request_error_rules: ErrorRules

    def __init__(
        self,
        *,
        transport: SyncTransport,
        api_key: str,
        http_error_handler: HTTPErrorHandler,
        stream_error_handler: StreamErrorHandler,
        error_rules: ErrorRules,
    ) -> None:
        super().__init__(_CloseableSyncTransport(transport))
        self.api_key = api_key
        self._request_http_error_handler = http_error_handler
        self._request_stream_error_handler = stream_error_handler
        self.error_rules = error_rules

    def _handle_http_error(self, http_error: Any) -> None:
        with (
            _request_error_rules_context(self.error_rules),
            _request_api_key_context(self.api_key),
        ):
            return self._request_http_error_handler(http_error)

    def _handle_stream_error(self, event: SSEEvent) -> None:
        with (
            _request_error_rules_context(self.error_rules),
            _request_api_key_context(self.api_key),
        ):
            return self._request_stream_error_handler(event)


class _CloseableSSEIterator:
    """Supply the lifecycle hook Core expects while forwarding real closure."""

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
    """Snapshot a transport and adapt accepted SSE sources missing close()."""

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


__all__ = ["KIMI_CHAT_COMPLETIONS_URL", "KimiSyncClient"]
