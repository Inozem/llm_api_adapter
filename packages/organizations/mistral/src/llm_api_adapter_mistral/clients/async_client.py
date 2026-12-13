"""Asynchronous transport calls for Mistral's official API."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, AsyncIterator, Callable, Mapping, Optional

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.async_streaming import async_request, async_stream_request
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_mapping import ErrorRules
from llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from llm_api_adapter.llms.transports import (
    HTTPErrorHandler,
    SSEEvent,
    StreamErrorHandler,
)

from .sync_client import (
    MISTRAL_OCR_URL,
    MISTRAL_RESPONSES_URL,
    _request_error_context,
    _MistralRequestView,
    _configure_mistral_client,
    MistralSyncClient,
)
from .. import ocr as mistral_ocr


class MistralAsyncClient(OpenAICompatibleAsyncClient, MistralSyncClient):
    """Use Core's async engine with Mistral's inherited native request policy."""

    def __init__(self) -> None:
        """Initialize native async settings without constructing sync transport."""
        self.api_key = ""
        self.endpoint = MISTRAL_RESPONSES_URL
        self._api_variant_override = "responses"
        self._diagnostic_formatter = None
        self._adapter_http_error_handler: Optional[HTTPErrorHandler] = None
        self._adapter_stream_error_handler: Optional[StreamErrorHandler] = None

    @classmethod
    def _create_native_client(cls) -> MistralAsyncClient:
        """Create the reusable native async client without request credentials."""
        return cls()

    @classmethod
    def _create_async_client(
        cls,
        client: MistralAsyncClient,
        api_key: str,
        endpoint: str,
        http_error_handler: Optional[HTTPErrorHandler] = None,
        stream_error_handler: Optional[StreamErrorHandler] = None,
        *,
        error_rules: ErrorRules = LLMClientBase.error_rules,
    ) -> MistralAsyncClient:
        """Return a shallow request-local async client with native policy."""
        return _configure_mistral_client(
            client,
            api_key,
            endpoint,
            http_error_handler,
            stream_error_handler,
            error_rules,
        )

    async def chat(
        self,
        *,
        endpoint: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout_s: Optional[float],
        http_error_handler: Callable[[Any], None],
    ) -> dict[str, Any]:
        """Submit a legacy raw JSON request through the shared async seam."""
        view = self._async_request_view(headers, http_error_handler)
        response_data = await view._send_request(endpoint, payload, timeout_s)
        return _validated_response(
            response_data, "Mistral returned a non-object response"
        )

    async def responses(
        self, model: str, timeout: float | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Run inherited Responses preparation against a complete native URL."""
        endpoint = kwargs.pop("endpoint", self.endpoint)
        headers = kwargs.pop("headers", self._headers())
        http_error_handler = kwargs.pop(
            "http_error_handler",
            self._adapter_http_error_handler or self._handle_http_error,
        )
        payload = self._prepare_responses_payload_for_model(model, kwargs)
        return await self.chat(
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
    ) -> AsyncIterator[SSEEvent]:
        """Return lazy raw events through Core's runner and cleanup lifecycle."""
        view = self._async_request_view(
            headers, http_error_handler, stream_error_handler
        )
        return view._stream_request(endpoint, deepcopy(payload), timeout_s)

    def stream_responses(
        self, model: str, timeout: float | None = None, **kwargs: Any
    ) -> AsyncIterator[SSEEvent]:
        """Stream native Responses from the caller's complete resource URL."""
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

    async def ocr(
        self,
        *,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout_s: Optional[float],
        http_error_handler: Callable[[Any], None],
    ) -> dict[str, Any]:
        """Delegate the supported OCR entry point to its provider module."""
        return await mistral_ocr.apost_payload(
            self, headers, payload, timeout_s, http_error_handler
        )

    def _async_request_view(
        self,
        headers: Mapping[str, str],
        http_error_handler: HTTPErrorHandler,
        stream_error_handler: Optional[StreamErrorHandler] = None,
    ) -> _MistralAsyncRequestView:
        """Bind per-call headers and callbacks without mutable client state."""
        return _MistralAsyncRequestView(
            headers=headers,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
            error_rules=self.error_rules,
        )

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        """Resolve the package-level async JSON patch point at call time."""
        return await async_request(*args, **kwargs)

    def _get_async_stream_request(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[SSEEvent]:
        """Resolve the package-level async SSE patch point at stream-open time."""
        return async_stream_request(*args, **kwargs)


class _MistralAsyncRequestView(MistralAsyncClient, _MistralRequestView):
    """Snapshot one async request's headers and handlers for Core's runners."""

    def __init__(
        self,
        *,
        headers: Mapping[str, str],
        http_error_handler: HTTPErrorHandler,
        stream_error_handler: Optional[StreamErrorHandler],
        error_rules: ErrorRules,
    ) -> None:
        super().__init__()
        self._request_headers = dict(headers)
        self._request_http_error_handler = http_error_handler
        self._request_stream_error_handler = stream_error_handler
        self.error_rules = error_rules

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        """Keep the caller's HTTP callback identity at the transport boundary."""
        handler = kwargs.get("http_error_handler")
        if getattr(handler, "__self__", None) is self:
            kwargs["http_error_handler"] = self._request_http_error_handler
        owner = getattr(self._request_http_error_handler, "__self__", None)
        formatter = getattr(owner, "_format_diagnostic", None)
        with _request_error_context(
            self._api_key_from_headers(self._request_headers),
            formatter if callable(formatter) else None,
            self.error_rules,
        ):
            return await super()._get_async_request(*args, **kwargs)

    def _get_async_stream_request(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[SSEEvent]:
        """Keep native stream callback identity at the async alias boundary."""
        handler = kwargs.get("http_error_handler")
        if getattr(handler, "__self__", None) is self:
            kwargs["http_error_handler"] = self._request_http_error_handler
        handler = kwargs.get("stream_error_handler")
        if handler is not None and getattr(handler, "__self__", None) is self:
            kwargs["stream_error_handler"] = self._request_stream_error_handler
        events = super()._get_async_stream_request(*args, **kwargs)
        owner = getattr(self._request_http_error_handler, "__self__", None)
        formatter = getattr(owner, "_format_diagnostic", None)
        return _ensure_closeable_async_iterator(
            events,
            (
                self._api_key_from_headers(self._request_headers),
                formatter if callable(formatter) else None,
                self.error_rules,
            ),
        )


class _CloseableAsyncIterator:
    """Provide Core's async close hook for legacy iterators that lack one."""

    _events: AsyncIterator[SSEEvent]

    def __init__(
        self,
        events: AsyncIterator[SSEEvent],
        request_context: tuple[str, Any, ErrorRules] | None = None,
    ) -> None:
        self._events = events
        self._request_context = request_context

    def __aiter__(self) -> _CloseableAsyncIterator:
        return self

    async def __anext__(self) -> SSEEvent:
        if self._request_context is None:
            return await self._events.__anext__()
        api_key, formatter, error_rules = self._request_context
        with _request_error_context(api_key, formatter, error_rules):
            return await self._events.__anext__()

    async def aclose(self) -> None:
        close = getattr(self._events, "aclose", None)
        if callable(close):
            await close()


def _ensure_closeable_async_iterator(
    events: AsyncIterator[SSEEvent],
    request_context: tuple[str, Any, ErrorRules] | None = None,
) -> AsyncIterator[SSEEvent]:
    """Keep real async close behavior and adapt legacy iterators locally."""
    if request_context is not None:
        return _CloseableAsyncIterator(events, request_context)
    if callable(getattr(events, "aclose", None)):
        return events
    return _CloseableAsyncIterator(events)


def _validated_response(
    response_data: Any, malformed_detail: str
) -> dict[str, Any]:
    """Validate the open JSON result at the native low-level boundary."""
    if not isinstance(response_data, dict):
        raise LLMAPIClientError(detail=malformed_detail)
    return response_data


__all__ = ["MistralAsyncClient"]
