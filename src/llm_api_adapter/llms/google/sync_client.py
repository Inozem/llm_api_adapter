from dataclasses import dataclass, field
import logging
from typing import Iterator, Mapping

# Existing tests patch requests.post through this module.
import requests

from ...errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIClientError,
    LLMAPIServerError,
    LLMAPITimeoutError,
)
from ..request_rules import apply_model_request_rules
from ..base_client import LLMClientBase
from ..transports import (
    SSEEvent,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
)

logger = logging.getLogger(__name__)

@dataclass
class GeminiSyncClient(LLMClientBase):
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
        return self._sync_transport.post_json(
            self._create_transport_request(url, payload, timeout_s),
            http_error_handler=self._handle_http_error,
        )

    def _stream_request(
        self, request: TransportRequest
    ) -> Iterator[SSEEvent]:
        events = self._sync_transport.post_sse(
            request,
            http_error_handler=self._handle_http_error,
            stream_error_handler=self._handle_stream_error,
        )
        try:
            for event in events:
                if self._is_failed_stream_event(event):
                    self._handle_stream_error(event)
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
        payload = event.data if isinstance(event.data, Mapping) else {}
        error = payload.get("error")
        error = error if isinstance(error, Mapping) else payload
        error_status = error.get("status") or error.get("code")
        error_message = error.get("message")
        detail = str(error_message or error_status or payload)
        self._raise_mapped_error(
            status_code=None,
            error_status=str(error_status) if error_status else None,
            error_message=str(error_message) if error_message else None,
            detail=detail,
        )

    def _handle_http_error(self, http_err):
        status_code = http_err.response.status_code
        try:
            error_json = http_err.response.json()
            error_status = error_json.get("error", {}).get("status", "")
            error_message = error_json.get("error", {}).get("message")
        except Exception:
            logger.warning("Failed to parse error response JSON", exc_info=True)
            error_status = ""
            error_message = None
        detail = error_message or str(http_err)
        self._raise_mapped_error(status_code, error_status, error_message, detail)

    def _raise_mapped_error(
        self,
        status_code: int | None,
        error_status: str | None,
        error_message: str | None,
        detail: str,
    ) -> None:
        if self._is_google_auth_error(status_code, error_status, error_message):
            raise LLMAPIAuthorizationError(detail=detail)
        if status_code == 429 or error_status in LLMAPIRateLimitError.google_api_errors:
            raise LLMAPIRateLimitError(detail=detail)
        if status_code is not None and 400 <= status_code < 500:
            raise LLMAPIClientError(detail=detail)
        if (
            (status_code is not None and 500 <= status_code < 600)
            or error_status in LLMAPIServerError.google_api_errors
        ):
            raise LLMAPIServerError(detail=detail)
        raise LLMAPIClientError(detail=detail)

    @staticmethod
    def _is_google_auth_error(
        status_code: int | None,
        error_status: str | None,
        error_message: str | None,
    ) -> bool:
        if status_code in (401, 403):
            return True
        if error_status in LLMAPIAuthorizationError.google_api_errors:
            return True
        if error_message:
            msg = error_message.lower()
            return any(
                k in msg
                for k in (
                    "api key not valid",
                    "api key invalid",
                    "api key not found",
                    "invalid api key",
                )
            )
        return False
