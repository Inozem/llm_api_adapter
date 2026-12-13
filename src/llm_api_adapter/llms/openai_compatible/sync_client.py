from copy import deepcopy
from dataclasses import dataclass, field
import logging
from typing import Any, Callable, Iterator, Mapping

from ..transports import (
    SSEEvent,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
)
from ..base_client import LLMClientBase
from .chat_completions import (
    _omit_numeric_sampling_defaults,
    prepare_compatible_chat_payload as _prepare_compatible_chat_payload,
)
from .responses import (
    prepare_compatible_responses_payload as _prepare_compatible_responses_payload,
)
from .errors import (
    OPENAI_ERROR_RULES,
    completed_failed_responses_error,
    error_fields,
    safe_provider_error,
)
from ..error_mapping import ErrorRules

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _OpenAIGenerationRequest:
    """A selected OpenAI operation and the arguments already bound to it."""

    operation: Callable[..., Any] = field(repr=False)
    timeout: float | None
    kwargs: Mapping[str, Any] = field(repr=False)


@dataclass
class OpenAICompatibleSyncClient(LLMClientBase):
    error_rules = ErrorRules(built_in_rules=OPENAI_ERROR_RULES)
    api_key: str
    endpoint: str
    transport: str = "requests"
    _sync_transport: SyncTransport = field(
        init=False,
        repr=False,
        compare=False,
    )
    _api_variant_override: str | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _diagnostic_formatter: Callable[[object], str] | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        self._sync_transport = self._create_sync_transport(self.transport)

    def _create_sync_transport(self, transport: str) -> SyncTransport:
        return create_sync_transport(transport)

    def __repr__(self) -> str:
        masked = f"{self.api_key[:8]}...{self.api_key[-4:]}" if len(self.api_key) > 12 else "***"
        result = f"OpenAICompatibleSyncClient(api_key='{masked}', endpoint='{self.endpoint}')"
        return self._format_diagnostic(result)

    def _set_diagnostic_formatter(
        self, formatter: Callable[[object], str] | None
    ) -> None:
        self._diagnostic_formatter = formatter

    def _format_diagnostic(self, value: object) -> Any:
        formatter = self._diagnostic_formatter
        return formatter(value) if formatter is not None else value

    def _set_api_variant(self, api_variant: str | None) -> None:
        """Set the instance-local protocol selected for this connection."""
        self._api_variant_override = api_variant

    def _generate(self, request: _OpenAIGenerationRequest):
        api_key = (
            self.api_key
            if getattr(self, "_api_variant_override", None) == "responses"
            else None
        )
        response = request.operation(timeout=request.timeout, **request.kwargs)
        if api_key is not None:
            self._raise_completed_responses_error(response, api_key=api_key)
        return response

    def _raise_completed_responses_error(
        self, response: Any, *, api_key: str
    ) -> None:
        error = completed_failed_responses_error(
            response,
            api_key=api_key,
            formatter=self._diagnostic_formatter,
            error_rules=self.error_rules,
        )
        if error is not None:
            raise error

    def complete(self, model: str, timeout: float | None = None, **kwargs):
        if self._should_use_responses_api(model):
            return self.responses(model=model, timeout=timeout, **kwargs)
        return self.chat_completion(model=model, timeout=timeout, **kwargs)

    def chat_completion(self, model: str, timeout: float | None = None, **kwargs):
        url = f"{self.endpoint}/chat/completions"
        payload = self._prepare_chat_payload_for_model(model, kwargs)
        response = self._send_request(url, payload, timeout)
        return response.json()

    def responses(self, model: str, timeout: float | None = None, **kwargs):
        url = f"{self.endpoint}/responses"
        payload = self._prepare_responses_payload_for_model(model, kwargs)
        response = self._send_request(url, payload, timeout)
        return response.json()

    def _generate_stream(
        self, request: Mapping[str, Any]
    ) -> Iterator[SSEEvent]:
        operation = _route_operation(
            self,
            "stream",
            _BASE_SYNC_STREAM,
            request.get("use_responses_api"),
        )
        return operation(timeout=request["timeout"], **request["kwargs"])

    def stream(self, model: str, timeout: float | None = None, **kwargs) -> Iterator[SSEEvent]:
        """Stream raw events from the configured API."""
        if self._should_use_responses_api(model):
            return self.stream_responses(model=model, timeout=timeout, **kwargs)
        return self.stream_chat_completion(model=model, timeout=timeout, **kwargs)

    def stream_chat_completion(
        self, model: str, timeout: float | None = None, **kwargs
    ) -> Iterator[SSEEvent]:
        """Stream raw Chat Completions SSE events without interpreting them."""
        url = f"{self.endpoint}/chat/completions"
        payload = self._prepare_chat_payload_for_model(model, kwargs, streaming=True)
        payload["stream"] = True
        return self._create_stream_iterator(url, payload, timeout)

    def stream_responses(
        self, model: str, timeout: float | None = None, **kwargs
    ) -> Iterator[SSEEvent]:
        """Stream raw Responses API SSE events without interpreting them."""
        url = f"{self.endpoint}/responses"
        payload = self._prepare_responses_payload_for_model(model, kwargs)
        payload["stream"] = True
        return self._create_stream_iterator(url, payload, timeout)

    def _should_use_responses_api(self, model: str) -> bool:
        return self._api_variant_override == "responses"

    def _prepare_chat_payload_for_model(
        self, model: str, kwargs: dict, *, streaming: bool = False
    ) -> dict:
        return _prepare_compatible_chat_payload(model, kwargs, streaming=streaming)

    def _prepare_responses_payload_for_model(self, model: str, kwargs: dict) -> dict:
        return _prepare_compatible_responses_payload(model, kwargs)

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _send_request(self, url: str, payload: dict, timeout: float | None = None):
        return self._sync_transport.post_json(
            TransportRequest(
                url=url,
                headers=self._headers(),
                payload=payload,
                timeout=timeout,
            ),
            http_error_handler=self._handle_http_error,
        )

    def _create_stream_iterator(
        self, url: str, payload: dict, timeout: float | None = None
    ) -> Iterator[SSEEvent]:
        operation = self._stream_request
        if (
            getattr(operation, "__func__", None) is _BASE_SYNC_STREAM_REQUEST
            and getattr(operation, "__self__", None) is self
        ):
            request = self._create_stream_transport_request(url, payload, timeout)
            return self._run_prepared_stream(request)
        return operation(url, payload, timeout)

    def _create_stream_transport_request(
        self, url: str, payload: dict, timeout: float | None = None
    ) -> TransportRequest:
        return TransportRequest(
            url=url,
            headers=self._headers(),
            payload=deepcopy(payload),
            timeout=timeout,
        )

    def _stream_request(
        self, url: str, payload: dict, timeout: float | None = None
    ) -> Iterator[SSEEvent]:
        request = TransportRequest(
            url=url,
            headers=self._headers(),
            payload=payload,
            timeout=timeout,
        )
        yield from self._run_prepared_stream(request)

    def _run_prepared_stream(self, request: TransportRequest) -> Iterator[SSEEvent]:
        stream_error_handler = self._stream_error_handler_for_request(request)
        events = self._sync_transport.post_sse(
            request,
            http_error_handler=self._handle_http_error,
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
        if event.event == "response.failed":
            return True
        return isinstance(event.data, Mapping) and event.data.get("type") == "response.failed"

    def _handle_stream_error(self, event: SSEEvent) -> None:
        self._handle_stream_error_for_key(event, self.api_key)

    def _stream_error_handler_for_request(self, request: TransportRequest):
        handler = self._handle_stream_error
        if getattr(handler, "__func__", None) is not _BASE_SYNC_STREAM_ERROR_HANDLER:
            return handler
        api_key = self._api_key_from_headers(request.headers)
        return lambda event: self._handle_stream_error_for_key(event, api_key)

    def _handle_stream_error_for_key(self, event: SSEEvent, api_key: str) -> None:
        payload = event.data if isinstance(event.data, Mapping) else {}
        response = payload.get("response")
        response_error = response.get("error") if isinstance(response, Mapping) else None
        error = response_error if isinstance(response_error, Mapping) else payload.get("error")
        error = error if isinstance(error, Mapping) else payload

        code, received_type, error_message = error_fields(error)
        detail = str(error_message or received_type or code or payload)
        self._raise_mapped_error(
            status_code=None,
            detail=detail,
            code=code,
            received_type=received_type,
            api_key=api_key,
        )

    def _handle_http_error(self, http_err):
        api_key = self._api_key_from_http_error(http_err)
        status_code = http_err.response.status_code
        try:
            error_json = http_err.response.json()
            error = error_json.get("error", {})
            if not isinstance(error, Mapping):
                raise TypeError("provider error must be an object")
            code, received_type, error_message = error_fields(error)
        except Exception as e:
            self._warn_http_parse_fallback(e)
            code = received_type = None
            error_message = None
        detail = error_message or str(http_err)
        self._raise_mapped_error(
            status_code,
            detail,
            code=code,
            received_type=received_type,
            api_key=api_key,
        )

    def _api_key_from_http_error(self, http_err: object) -> str:
        request = getattr(http_err, "request", None)
        if request is None:
            try:
                response = getattr(http_err, "response", None)
                request = getattr(response, "request", None) if response is not None else None
            except Exception:
                request = None
        headers = getattr(request, "headers", None) if request is not None else None
        return self._api_key_from_headers(headers)

    def _api_key_from_headers(self, headers: object) -> str:
        if isinstance(headers, Mapping):
            authorization = next(
                (
                    value
                    for name, value in headers.items()
                    if isinstance(name, str) and name.lower() == "authorization"
                ),
                None,
            )
            if isinstance(authorization, str) and authorization.startswith("Bearer "):
                return authorization[7:]
        return self.api_key

    def _warn_http_parse_fallback(self, error: Exception) -> None:
        logger.warning("Failed to parse error response: %s", self._format_diagnostic(error))

    def _raise_mapped_error(
        self,
        status_code: int | None,
        detail: str,
        *,
        code: object = None,
        received_type: object = None,
        api_key: str | None = None,
    ) -> None:
        diagnostics = safe_provider_error(
            http_status=status_code,
            code=code,
            error_type=received_type,
            api_key=self.api_key if api_key is None else api_key,
            formatter=self._diagnostic_formatter,
        )
        effective_type = received_type or code
        built_in_type = effective_type if isinstance(effective_type, str) else None
        selected = self.error_rules.select(
            http_status=status_code,
            code=code if isinstance(code, (str, int)) and not isinstance(code, bool) else None,
            error_type=received_type if isinstance(received_type, str) else None,
            built_in_error_type=built_in_type,
            matching_message=detail,
            detail=detail,
            provider_error=diagnostics,
        )
        raise selected

_BASE_SYNC_STREAM = OpenAICompatibleSyncClient.stream
_BASE_SYNC_STREAM_REQUEST = OpenAICompatibleSyncClient._stream_request
_BASE_SYNC_STREAM_ERROR_HANDLER = OpenAICompatibleSyncClient._handle_stream_error


def _route_operation(
    client: Any,
    method_name: str,
    base_method: Any,
    use_responses_api: bool | None,
) -> Any:
    """Bind a selected protocol for the original built-in dispatcher."""
    operation = getattr(client, method_name)
    if (
        getattr(operation, "__func__", None) is base_method
        and getattr(operation, "__self__", None) is client
    ):
        if method_name == "stream":
            if use_responses_api is None:
                return operation
            return (
                client.stream_responses
                if use_responses_api
                else client.stream_chat_completion
            )
        return client.responses if use_responses_api else client.chat_completion
    return operation


__all__ = ["OpenAICompatibleSyncClient"]
