"""Asynchronous execution shared by native and compatible OpenAI clients."""

from __future__ import annotations

from contextlib import aclosing
from typing import Any, AsyncIterator, Mapping

from ..async_streaming import async_request, async_stream_request
from ..streaming import SSEEvent
from ..transports import TransportRequest
from .sync_client import (
    OpenAICompatibleSyncClient,
    _OpenAIGenerationRequest,
    _route_operation,
)


class _AsyncExecutionMixin:
    """Async HTTP/SSE engine shared by the native and generic clients."""

    async def _generate(self, request: _OpenAIGenerationRequest):
        api_key = (
            self.api_key
            if getattr(self, "_api_variant_override", None) == "responses"
            else None
        )
        response = await request.operation(timeout=request.timeout, **request.kwargs)
        if api_key is not None:
            self._raise_completed_responses_error(response, api_key=api_key)
        return response

    async def complete(self, model: str, timeout: float | None = None, **kwargs):
        if self._should_use_responses_api(model):
            return await self.responses(model=model, timeout=timeout, **kwargs)
        return await self.chat_completion(model=model, timeout=timeout, **kwargs)

    async def chat_completion(
        self, model: str, timeout: float | None = None, **kwargs
    ):
        url = f"{self.endpoint}/chat/completions"
        payload = self._prepare_chat_payload_for_model(model, kwargs)
        return await self._send_request(url, payload, timeout)

    async def responses(self, model: str, timeout: float | None = None, **kwargs):
        url = f"{self.endpoint}/responses"
        payload = self._prepare_responses_payload_for_model(model, kwargs)
        return await self._send_request(url, payload, timeout)

    def _generate_stream(
        self, request: Mapping[str, Any]
    ) -> AsyncIterator[SSEEvent]:
        operation = _route_operation(
            self,
            "stream",
            _BASE_ASYNC_STREAM,
            request.get("use_responses_api"),
        )
        return operation(timeout=request["timeout"], **request["kwargs"])

    def stream(
        self, model: str, timeout: float | None = None, **kwargs
    ) -> AsyncIterator[SSEEvent]:
        """Stream raw events from the configured API."""
        if self._should_use_responses_api(model):
            return self.stream_responses(model=model, timeout=timeout, **kwargs)
        return self.stream_chat_completion(model=model, timeout=timeout, **kwargs)

    def stream_chat_completion(
        self, model: str, timeout: float | None = None, **kwargs
    ) -> AsyncIterator[SSEEvent]:
        """Return raw Chat Completions SSE events without interpreting them."""
        url = f"{self.endpoint}/chat/completions"
        payload = self._prepare_chat_payload_for_model(model, kwargs, streaming=True)
        payload["stream"] = True
        return self._create_stream_iterator(url, payload, timeout)

    def stream_responses(
        self, model: str, timeout: float | None = None, **kwargs
    ) -> AsyncIterator[SSEEvent]:
        """Return raw Responses API SSE events without interpreting them."""
        url = f"{self.endpoint}/responses"
        payload = self._prepare_responses_payload_for_model(model, kwargs)
        payload["stream"] = True
        return self._create_stream_iterator(url, payload, timeout)

    async def _get_async_request(self, *args, **kwargs):
        return await async_request(*args, **kwargs)

    def _get_async_stream_request(self, *args, **kwargs):
        return async_stream_request(*args, **kwargs)

    async def _send_request(
        self,
        url: str,
        payload: dict,
        timeout: float | None = None,
    ):
        return await self._get_async_request(
            url,
            headers=self._headers(),
            payload=payload,
            timeout=timeout,
            http_error_handler=self._handle_http_error,
        )

    def _create_stream_iterator(
        self, url: str, payload: dict, timeout: float | None = None
    ) -> AsyncIterator[SSEEvent]:
        operation = self._stream_request
        if (
            getattr(operation, "__func__", None) is _BASE_ASYNC_STREAM_REQUEST
            and getattr(operation, "__self__", None) is self
        ):
            request = self._create_stream_transport_request(url, payload, timeout)
            return self._run_prepared_stream(request)
        return operation(url, payload, timeout)

    async def _stream_request(
        self,
        url: str,
        payload: dict,
        timeout: float | None = None,
    ) -> AsyncIterator[SSEEvent]:
        request = TransportRequest(
            url=url,
            headers=self._headers(),
            payload=payload,
            timeout=timeout,
        )
        async with aclosing(self._run_prepared_stream(request)) as events:
            async for event in events:
                yield event

    async def _run_prepared_stream(
        self, request: TransportRequest
    ) -> AsyncIterator[SSEEvent]:
        stream_error_handler = self._stream_error_handler_for_request(request)
        events = self._get_async_stream_request(
            request.url,
            headers=request.headers_dict(),
            payload=request.payload,
            timeout=request.timeout,
            http_error_handler=self._handle_http_error,
            stream_error_handler=stream_error_handler,
        )
        try:
            async for event in events:
                if self._is_failed_stream_event(event):
                    stream_error_handler(event)
                yield event
        finally:
            await events.aclose()


class OpenAICompatibleAsyncClient(_AsyncExecutionMixin, OpenAICompatibleSyncClient):
    """Call compatible JSON and SSE endpoints asynchronously."""

    def __repr__(self) -> str:
        masked = f"{self.api_key[:8]}...{self.api_key[-4:]}" if len(self.api_key) > 12 else "***"
        return self._format_diagnostic(
            f"OpenAICompatibleAsyncClient(api_key='{masked}', endpoint='{self.endpoint}')"
        )


_BASE_ASYNC_STREAM_REQUEST = _AsyncExecutionMixin._stream_request
_BASE_ASYNC_STREAM = _AsyncExecutionMixin.stream


__all__ = ["OpenAICompatibleAsyncClient"]
