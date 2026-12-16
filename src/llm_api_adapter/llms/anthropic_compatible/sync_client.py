"""Synchronous execution for generic Anthropic Messages connections."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from copy import deepcopy
from collections.abc import Iterator, Mapping
from typing import Any

from ...adapters.compatible_connection import (
    _redact_compatible_diagnostic,
    _validate_api_root,
)
from ...errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIError,
)
from ..transports import (
    SSEEvent,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
)
from ..base_client import LLMClientBase
from ..error_diagnostics import error_fields
from .errors import (
    ANTHROPIC_COMPATIBLE_ERROR_POLICY,
    classify_messages_error,
    safe_messages_provider_error,
)

logger = logging.getLogger(__name__)
_REQUEST_API_KEY: ContextVar[str | None] = ContextVar("messages_request_api_key", default=None)


def build_messages_transport_request(
    url: str, headers: Mapping[str, str], payload: dict,
    timeout_s: float | None = None,
) -> TransportRequest:
    """Build one Messages request from request-local prepared values."""
    return TransportRequest(
        url=url, headers=headers, payload=payload, timeout=timeout_s
    )


class _SyncMessagesExecutionMixin:
    """Execute already prepared Messages requests without instance routing."""

    error_rules = ANTHROPIC_COMPATIBLE_ERROR_POLICY

    def _create_transport_request(
        self,
        url: str,
        payload: dict,
        timeout_s: float | None = None,
        *,
        copy_payload: bool = False,
    ) -> TransportRequest:
        """Bind the existing Messages envelope at the caller's established point."""
        return build_messages_transport_request(
            url, self._headers(), dict(payload) if copy_payload else payload,
            timeout_s,
        )

    def _create_sync_transport(self, transport: str) -> SyncTransport:
        return create_sync_transport(transport)

    def _execute_prepared_request(self, request: TransportRequest) -> Any:
        try:
            return self._call_with_request_key(
                request,
                self._get_sync_transport().post_json,
                request,
                http_error_handler=self._handle_http_error,
            )
        except (LLMAPIError, json.JSONDecodeError) as exc:
            self._raise_request_execution_error(exc, request)

    def _execute_prepared_stream(
        self, request: TransportRequest
    ) -> Iterator[SSEEvent]:
        events = None
        request_api_key = self._request_api_key(request)
        primary_error: BaseException | None = None
        try:
            events = self._call_with_api_key(
                request_api_key,
                self._get_sync_transport().post_sse,
                request,
                http_error_handler=self._handle_http_error,
                stream_error_handler=self._handle_stream_error,
            )
            iterator = iter(events)
            while True:
                try:
                    event = self._call_with_api_key(request_api_key, next, iterator)
                except StopIteration:
                    break
                yield event
        except BaseException as exc:
            primary_error = exc
            if isinstance(exc, LLMAPIError):
                self._raise_request_execution_error(exc, request)
            raise
        finally:
            if events is not None:
                try:
                    close = getattr(events, "close", None)
                    if close is not None:
                        self._call_with_api_key(request_api_key, close)
                except BaseException as close_error:
                    if primary_error is None:
                        if isinstance(close_error, LLMAPIError):
                            self._raise_request_execution_error(close_error, request)
                        raise

    def _get_sync_transport(self) -> SyncTransport:
        return self._sync_transport

    def _prepare_chat_payload_for_model(self, model: str, kwargs: dict) -> dict:
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a nonempty string")
        payload = dict(kwargs)
        payload["model"] = model
        return payload

    @staticmethod
    def _request_api_key(request: TransportRequest) -> str:
        for name, value in request.headers.items():
            if name.lower() == "x-api-key" and isinstance(value, str):
                return value
        return ""

    def _call_with_api_key(self, api_key: str, function, *args, **kwargs):
        token = _REQUEST_API_KEY.set(api_key)
        try:
            return function(*args, **kwargs)
        finally:
            _REQUEST_API_KEY.reset(token)

    def _call_with_request_key(self, request: TransportRequest, function, *args, **kwargs):
        return self._call_with_api_key(
            self._request_api_key(request), function, *args, **kwargs
        )

    def _raise_request_execution_error(
        self, error: BaseException, request: TransportRequest
    ) -> None:
        token = _REQUEST_API_KEY.set(self._request_api_key(request))
        try:
            self._raise_execution_error(error)
        finally:
            _REQUEST_API_KEY.reset(token)

    def _handle_http_error(self, error: Any) -> None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        code = error_type = error_message = None
        try:
            body = response.json()
            value = body.get("error", {}) if isinstance(body, Mapping) else {}
            code, error_type, error_message = error_fields(value)
        except Exception as exc:
            logger.warning("Could not read Messages error body: %s", self._format_diagnostic(type(exc).__name__))

        raise classify_messages_error(
            self,
            http_status=status,
            code=code,
            error_type=error_type,
            matching_error_type=error_type or code,
            message=error_message,
            api_key=(getattr(self, "api_key", ""), _REQUEST_API_KEY.get() or ""),
            fallback_detail=error,
        ) from None

    def _handle_stream_error(self, event: SSEEvent) -> None:
        payload = event.data if isinstance(event.data, Mapping) else {}
        value = payload.get("error")
        value = value if isinstance(value, Mapping) else payload
        code, error_type, message = error_fields(value)
        matching_error_type = error_type or code
        if value is payload and error_type == "error":
            error_type = None
        raise classify_messages_error(
            self,
            http_status=None,
            code=code,
            error_type=error_type,
            matching_error_type=matching_error_type,
            message=message,
            api_key=(getattr(self, "api_key", ""), _REQUEST_API_KEY.get() or ""),
        ) from None

    def _safe_detail(self, error_type: Any, message: Any, fallback: Any = None) -> str:
        detail = message if isinstance(message, str) and message else None
        if detail is None and isinstance(error_type, str) and error_type:
            detail = error_type
        if detail is None and fallback is not None:
            # Exception text is useful for transport failures; response/event
            # mappings are deliberately never stringified here.
            detail = str(fallback)
        if detail is None:
            return "Messages request failed."
        return str(self._format_diagnostic(str(detail)))

    def _format_diagnostic(self, value: object) -> str:
        key = getattr(self, "api_key", "")
        if not isinstance(key, str):
            key = ""
        result = _redact_compatible_diagnostic(value, key)
        request_key = _REQUEST_API_KEY.get()
        if request_key:
            result = _redact_compatible_diagnostic(result, request_key)
        return result

    def _raise_safe_execution_error(self, error: LLMAPIError) -> None:
        message = self._format_diagnostic(error.message)
        detail = (
            None
            if error.detail is None
            else self._format_diagnostic(error.detail)
        )
        clone = type(error)(message=message, detail=detail)
        if error.provider_error is not None:
            clone.provider_error = safe_messages_provider_error(
                error.provider_error,
                (getattr(self, "api_key", ""), _REQUEST_API_KEY.get() or ""),
                self._format_diagnostic,
            )
        raise clone from None

    def _raise_execution_error(self, error: BaseException) -> None:
        """Provider hook; native bridges can preserve their own exception object."""
        raise error


class AnthropicCompatibleSyncClient(_SyncMessagesExecutionMixin, LLMClientBase):
    """Use a caller supplied Messages API root and exact model identifier."""

    def __init__(
        self, api_key: str, endpoint: str, transport: str = "requests"
    ) -> None:
        self._initialize_compatible(api_key, endpoint, transport)

    def _initialize_compatible(
        self,
        api_key: str,
        endpoint: str,
        transport: str,
        *,
        initialize_sync_transport: bool = True,
    ) -> None:
        if not isinstance(api_key, str) or not api_key:
            raise ValueError("api_key must be a nonempty string")
        self.endpoint = _validate_api_root(endpoint, resource_paths=("/messages",))
        self.api_key = api_key
        self.transport = transport
        if initialize_sync_transport:
            self._sync_transport = self._create_sync_transport(transport)

    def __repr__(self) -> str:
        return self._format_client_repr()

    def _format_client_repr(self) -> str:
        safe_endpoint = self._format_diagnostic(self.endpoint)
        return (
            f"{type(self).__name__}(api_key='***', "
            f"endpoint={safe_endpoint!r})"
        )

    def _generate(self, request: TransportRequest) -> Any:
        return self._execute_prepared_request(request).json()

    def chat_completion(self, model: str, timeout_s: float | None = None, **wire_payload: Any):
        url, payload = self._request_data(model, wire_payload, stream=False)
        return self._send_request(url, payload, timeout_s).json()

    def _generate_stream(self, request: TransportRequest) -> Iterator[SSEEvent]:
        return self._execute_prepared_stream(request)

    def stream(self, model: str, timeout_s: float | None = None, **wire_payload: Any):
        url, payload = self._request_data(model, wire_payload, stream=True)
        payload = deepcopy(payload)
        return self._stream_request(url, payload, timeout_s)

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }

    def _request_data(self, model: str, kwargs: dict, *, stream: bool) -> tuple[str, dict]:
        """Bind the destination before invoking an overridable payload hook."""
        url = f"{self.endpoint}/messages"
        payload = self._prepare_chat_payload_for_model(model, kwargs)
        if stream:
            payload["stream"] = True
        return url, payload

    def _send_request(self, url: str, payload: dict, timeout_s: float | None = None):
        return self._execute_prepared_request(
            self._create_transport_request(url, payload, timeout_s, copy_payload=True)
        )

    def _stream_request(self, url: str, payload: dict, timeout_s: float | None = None):
        return self._execute_prepared_stream(
            self._create_transport_request(url, payload, timeout_s, copy_payload=True)
        )

    def _raise_execution_error(self, error: BaseException) -> None:
        if isinstance(error, json.JSONDecodeError) or (
            isinstance(error, LLMAPIClientError)
            and isinstance(error.__cause__, json.JSONDecodeError)
        ):
            raise LLMAPIClientError(detail="Malformed JSON response.") from None
        assert isinstance(error, LLMAPIError)
        self._raise_safe_execution_error(error)


__all__ = ["AnthropicCompatibleSyncClient"]
