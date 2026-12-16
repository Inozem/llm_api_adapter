from dataclasses import dataclass, field
from functools import partial
import logging
from typing import Iterator, Mapping

# Existing tests patch requests.post through this module.
import requests

from ..request_rules import apply_model_request_rules
from ..base_client import LLMClientBase
from ..error_diagnostics import error_fields, safe_provider_error
from .errors import GOOGLE_ERROR_RULES
from ..transports import (
    SSEEvent,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
)

logger = logging.getLogger(__name__)

@dataclass
class GeminiSyncClient(LLMClientBase):
    error_rules = GOOGLE_ERROR_RULES
    api_key: str
    endpoint: str = "https://generativelanguage.googleapis.com/v1beta"
    transport: str = "requests"
    _sync_transport: SyncTransport = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        self._sync_transport = create_sync_transport(self.transport)

    def __repr__(self) -> str:
        masked = f"{self.api_key[:8]}...{self.api_key[-4:]}" if len(self.api_key) > 12 else "***"
        return f"GeminiSyncClient(api_key='{masked}', endpoint='{self.endpoint}')"

    def chat_completion(self, model: str, timeout_s: float | None = None, **kwargs):
        url, payload = self._request_data(
            model,
            kwargs,
            stream=False,
        )
        response = self._send_request(url, payload, timeout_s)
        return response.json()

    def _generate(self, request: dict):
        return self.chat_completion(**request)

    def stream(
        self, model: str, timeout_s: float | None = None, **kwargs
    ) -> Iterator[SSEEvent]:
        """Yield raw GenerateContent response events from Gemini.

        The URL, payload, and headers are prepared at the call. HTTP opens on
        first iteration.
        """
        request = self._prepare_stream_request(model, kwargs, timeout_s)
        return self._stream_request(request)

    def _generate_stream(self, request: dict) -> Iterator[SSEEvent]:
        return self.stream(
            model=request["model"],
            timeout_s=request["timeout_s"],
            **request["payload"],
        )

    def _request_data(
        self,
        model: str,
        kwargs: dict,
        *,
        stream: bool,
    ) -> tuple[str, dict]:
        route = (
            ":streamGenerateContent?alt=sse"
            if stream
            else ":generateContent"
        )
        url = f"{self.endpoint}/models/{model}{route}"
        payload = self._prepare_chat_payload_for_model(model, kwargs)
        return url, payload

    def _prepare_stream_request(
        self,
        model: str,
        kwargs: dict,
        timeout_s: float | None,
    ) -> TransportRequest:
        url, payload = self._request_data(model, kwargs, stream=True)
        return self._create_transport_request(url, payload, timeout_s)

    def _create_transport_request(
        self,
        url: str,
        payload: dict,
        timeout_s: float | None = None,
    ) -> TransportRequest:
        return TransportRequest(
            url=url,
            headers=self._headers(),
            payload=payload,
            timeout=timeout_s,
        )

    def _prepare_chat_payload_for_model(self, model: str, kwargs: dict) -> dict:
        payload, _ = apply_model_request_rules(
            "google",
            model,
            {"model": model, **kwargs},
        )
        return payload

    def _headers(self):
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json"
        }

    def _send_request(self, url: str, payload: dict, timeout_s: float | None = None):
        request = self._create_transport_request(url, payload, timeout_s)
        api_key = self._api_key_from_headers(request.headers)
        http_error_handler, _ = self._bound_error_handlers(api_key)
        return self._sync_transport.post_json(
            request,
            http_error_handler=http_error_handler,
        )

    def _stream_request(
        self, request: TransportRequest
    ) -> Iterator[SSEEvent]:
        api_key = self._api_key_from_headers(request.headers)
        http_error_handler, stream_error_handler = self._bound_error_handlers(api_key)
        events = self._sync_transport.post_sse(
            request,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
        )
        try:
            for event in events:
                if self._is_failed_stream_event(event):
                    stream_error_handler(event)
                yield event
        finally:
            events.close()

    @staticmethod
    def _is_failed_stream_event(event: SSEEvent) -> bool:
        return (
            isinstance(event.data, Mapping)
            and isinstance(event.data.get("error"), Mapping)
        )

    def _handle_stream_error(self, event: SSEEvent) -> None:
        self._handle_stream_error_for_key(event, self.api_key)

    def _handle_stream_error_for_key(self, event: SSEEvent, api_key: str) -> None:
        payload = event.data if isinstance(event.data, Mapping) else {}
        error = payload.get("error")
        error = error if isinstance(error, Mapping) else payload
        code, error_status, raw_error_message = error_fields(error, type_field="status")
        effective_status = error_status or code
        error_message = str(raw_error_message) if raw_error_message else None
        detail = str(error_message or effective_status or payload)
        self._raise_mapped_error(
            status_code=None,
            error_status=effective_status,
            error_message=error_message,
            detail=detail,
            code=code,
            diagnostic_status=error_status,
            api_key=api_key,
        )

    def _handle_http_error(self, http_err):
        try:
            request = getattr(http_err, "request", None)
        except Exception:
            request = None
        if request is None:
            try:
                response = getattr(http_err, "response", None)
                request = getattr(response, "request", None) if response is not None else None
            except Exception:
                request = None
        try:
            headers = getattr(request, "headers", None)
        except Exception:
            headers = None
        self._handle_http_error_for_key(
            http_err,
            self._api_key_from_headers(headers),
        )

    def _handle_http_error_for_key(self, http_err, api_key: str):
        status_code = http_err.response.status_code
        try:
            error_json = http_err.response.json()
            error = error_json.get("error")
            code, error_status, error_message = error_fields(error, type_field="status")
        except Exception:
            logger.warning("Failed to parse error response JSON", exc_info=True)
            code = error_status = None
            error_message = None
        detail = error_message or str(http_err)
        self._raise_mapped_error(
            status_code,
            error_status,
            error_message,
            detail,
            code=code,
            diagnostic_status=error_status,
            api_key=api_key,
        )

    def _raise_mapped_error(
        self,
        status_code: int | None,
        error_status: object,
        error_message: object,
        detail: str,
        *,
        code: object = None,
        diagnostic_status: object = None,
        api_key: str | tuple[str, ...] | None = None,
    ) -> None:
        api_keys = (self.api_key,) if api_key is None else (
            (*api_key, self.api_key) if isinstance(api_key, tuple) else (api_key, self.api_key)
        )
        safe_diagnostics = safe_provider_error(
            http_status=status_code,
            code=None if code == "" else code,
            error_type=None if diagnostic_status == "" else diagnostic_status,
            api_key=api_keys,
        )
        selected = self.error_rules.select(
            http_status=status_code,
            code=code if isinstance(code, (str, int)) and not isinstance(code, bool) else None,
            error_type=diagnostic_status if isinstance(diagnostic_status, str) else None,
            built_in_error_type=error_status if isinstance(error_status, str) else None,
            matching_message=error_message.lower() if error_message else None,
            detail=detail,
            provider_error=safe_diagnostics,
        )
        raise selected

    def _bound_error_handlers(self, api_key: str):
        """Bind the prepared key to default handlers, preserving overrides."""
        http_error_handler = self._handle_http_error
        if getattr(http_error_handler, "__func__", None) is _ORIGINAL_HTTP_ERROR_HANDLER:
            http_error_handler = partial(self._handle_http_error_for_key, api_key=api_key)

        stream_error_handler = self._handle_stream_error
        if getattr(stream_error_handler, "__func__", None) is _ORIGINAL_STREAM_ERROR_HANDLER:
            stream_error_handler = partial(self._handle_stream_error_for_key, api_key=api_key)
        return http_error_handler, stream_error_handler

    def _api_key_from_headers(self, headers: object) -> str:
        if isinstance(headers, Mapping):
            for name, value in headers.items():
                if isinstance(name, str) and name.lower() == "x-goog-api-key":
                    return value if isinstance(value, str) else self.api_key
        return self.api_key


_ORIGINAL_HTTP_ERROR_HANDLER = GeminiSyncClient._handle_http_error
_ORIGINAL_STREAM_ERROR_HANDLER = GeminiSyncClient._handle_stream_error
