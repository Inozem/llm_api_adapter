"""Asynchronous client for DeepSeek's official Responses API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Mapping

from llm_api_adapter.errors.llm_api_error import LLMAPIError
from llm_api_adapter.llms.base_client import LLMClientBase

from llm_api_adapter.llms.async_streaming import (
    async_multipart_request,
    async_request,
    async_stream_request,
)
from llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from llm_api_adapter.llms.transports import SSEEvent

from ..files import upload_pdf_async
from .sync_client import (
    DEEPSEEK_RESPONSES_URL,
    DeepSeekResponsesSyncClient,
    _completed_result,
    _generation_payload,
)


class _DeepSeekAsyncRequestBinding(LLMClientBase):
    """Adapt completed and streaming dispatch to DeepSeek's native client."""

    def __init__(
        self,
        client: "DeepSeekResponsesAsyncClient",
        *,
        on_completed_dispatch: Callable[[], None],
        redact_pdf_error: Callable[[LLMAPIError], LLMAPIError | None],
    ) -> None:
        self._client = client
        self._on_completed_dispatch = on_completed_dispatch
        self._redact_pdf_error = redact_pdf_error

    _generate = OpenAICompatibleAsyncClient._generate
    _generate_stream = OpenAICompatibleAsyncClient._generate_stream

    @staticmethod
    def _should_use_responses_api(model: str) -> bool:
        del model
        return True

    async def complete(self, model: str, timeout: float | None = None, **parameters: Any):
        self._on_completed_dispatch()
        try:
            return await self._client.create(model=model, timeout=timeout, **parameters)
        except LLMAPIError as error:
            redacted = self._redact_pdf_error(error)
            if redacted is not None:
                raise redacted from None
            raise

    def stream(self, model: str, timeout: float | None = None, **parameters: Any):
        return self._client.stream(model=model, timeout=timeout, **parameters)


@dataclass(repr=False, init=False)
class DeepSeekResponsesAsyncClient(OpenAICompatibleAsyncClient):
    """Use Core's async engines with native DeepSeek request policy."""

    api_key: str
    endpoint: str = DEEPSEEK_RESPONSES_URL
    __match_args__ = ("api_key", "endpoint")

    def __init__(
        self,
        api_key: str,
        endpoint: str = DEEPSEEK_RESPONSES_URL,
    ) -> None:
        """Retain the native constructor without creating a sync transport."""
        self.api_key = api_key
        self.endpoint = endpoint
        self._api_variant_override = "responses"
        self._diagnostic_formatter = None

    def __repr__(self) -> str:
        """Retain the opaque native representation without credential data."""
        return object.__repr__(self)

    @classmethod
    def _create_native_client(
        cls,
        api_key: str,
        endpoint: str = DEEPSEEK_RESPONSES_URL,
    ) -> DeepSeekResponsesAsyncClient:
        """Create the reusable native async client without sync transport state."""
        return cls(api_key=api_key, endpoint=endpoint)

    @classmethod
    def _create_async_client(
        cls,
        client: "DeepSeekResponsesAsyncClient",
        *,
        on_completed_dispatch: Callable[[], None],
        redact_pdf_error: Callable[[LLMAPIError], LLMAPIError | None],
    ) -> _DeepSeekAsyncRequestBinding:
        return _DeepSeekAsyncRequestBinding(
            client,
            on_completed_dispatch=on_completed_dispatch,
            redact_pdf_error=redact_pdf_error,
        )

    async def create(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Create a Responses result through Core's inherited JSON engine."""
        result = await self._send_request(
            self.endpoint,
            _generation_payload(model, parameters),
            timeout,
        )
        return _completed_result(result)

    def stream(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> AsyncIterator[SSEEvent]:
        """Bind native request data before returning Core's lazy stream."""
        endpoint = self.endpoint
        api_key = self.api_key
        payload = _generation_payload(model, parameters, stream=True)
        headers = self._headers()
        http_error_handler = self._handle_http_error
        stream_error_handler = self._handle_stream_error
        events = async_stream_request(
            endpoint,
            headers=headers,
            payload=payload,
            timeout=timeout,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
        )
        source = _CloseableAsyncIterator(events)
        view = self._async_request_view(
            api_key=api_key,
            endpoint=endpoint,
            headers=headers,
            events=source,
        )
        return _CloseableAsyncStream(
            view._stream_request(endpoint, payload, timeout),
            source,
        )

    async def _upload_pdf(
        self,
        content: bytes,
        timeout: float | None = None,
    ) -> str:
        """Upload one PDF asynchronously and return its private receipt."""
        return await upload_pdf_async(
            content,
            api_key=self.api_key,
            timeout=timeout,
            http_error_handler=self._handle_file_upload_http_error,
            multipart_request=async_multipart_request,
        )

    def _async_request_view(
        self,
        *,
        api_key: str,
        endpoint: str,
        headers: Mapping[str, str],
        events: AsyncIterator[SSEEvent],
    ) -> "_DeepSeekAsyncRequestView":
        """Bind the already captured native request and source to Core."""
        return _DeepSeekAsyncRequestView(
            api_key=api_key,
            endpoint=endpoint,
            headers=headers,
            events=events,
        )

    @staticmethod
    def _handle_file_upload_http_error(error: Any) -> None:
        DeepSeekResponsesSyncClient._handle_file_upload_http_error(error)

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        """Resolve the native module JSON patch point for each invocation."""
        return await async_request(*args, **kwargs)

    @staticmethod
    def _handle_http_error(error: Any) -> None:
        DeepSeekResponsesSyncClient._handle_http_error(error)

    @staticmethod
    def _handle_stream_error(event: SSEEvent) -> None:
        DeepSeekResponsesSyncClient._handle_stream_error(event)


class _DeepSeekAsyncRequestView(DeepSeekResponsesAsyncClient):
    """Bind one native async stream to Core without shared client state."""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        headers: Mapping[str, str],
        events: AsyncIterator[SSEEvent],
    ) -> None:
        super().__init__(api_key, endpoint)
        self._headers_snapshot = dict(headers)
        self._events = events

    def _headers(self) -> dict[str, str]:
        return dict(self._headers_snapshot)

    def _get_async_stream_request(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterator[SSEEvent]:
        del args, kwargs
        return self._events

    @staticmethod
    def _is_failed_stream_event(event: SSEEvent) -> bool:
        """Leave DeepSeek semantic failure events to native response parsing."""
        del event
        return False


class _CloseableAsyncIterator:
    """Adapt an async source with close-once, error-preserving cleanup."""

    def __init__(self, events: AsyncIterator[SSEEvent]) -> None:
        self._events = events
        self._closed = False
        self._iteration_failed = False

    def __aiter__(self) -> "_CloseableAsyncIterator":
        return self

    async def __anext__(self) -> SSEEvent:
        try:
            return await self._events.__anext__()
        except StopAsyncIteration:
            raise
        except BaseException:
            self._iteration_failed = True
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._events, "aclose", None)
        if not callable(close):
            return
        try:
            await close()
        except BaseException:
            if self._iteration_failed:
                return
            raise


class _CloseableAsyncStream:
    """Expose Core's stream and own the source from the instant of return."""

    def __init__(
        self,
        events: AsyncIterator[SSEEvent],
        source: _CloseableAsyncIterator,
    ) -> None:
        self._events = events
        self._source = source

    def __aiter__(self) -> "_CloseableAsyncStream":
        return self

    async def __anext__(self) -> SSEEvent:
        return await self._events.__anext__()

    async def aclose(self) -> None:
        await self._events.aclose()
        await self._source.aclose()


DeepSeekResponsesAsyncClient.__dataclass_fields__ = {
    name: DeepSeekResponsesAsyncClient.__dataclass_fields__[name]
    for name in ("api_key", "endpoint")
}


DeepSeekAsyncClient = DeepSeekResponsesAsyncClient


__all__ = ["DeepSeekResponsesAsyncClient", "DeepSeekAsyncClient"]
