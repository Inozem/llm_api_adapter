from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator

from ..async_streaming import async_request, async_stream_request
from ..streaming import SSEEvent
from ..transports import SyncTransport, TransportRequest, validate_sync_transport
from .sync_client import GeminiSyncClient


@dataclass
class GeminiAsyncClient(GeminiSyncClient):
    """Google Generate Content client using nonblocking HTTPX requests."""

    def __post_init__(self) -> None:
        validate_sync_transport(self.transport)
        self._sync_transport: SyncTransport | None = None

    def __repr__(self) -> str:
        masked = (
            f"{self.api_key[:8]}...{self.api_key[-4:]}"
            if len(self.api_key) > 12
            else "***"
        )
        return f"GeminiAsyncClient(api_key='{masked}', endpoint='{self.endpoint}')"

    async def chat_completion(
        self,
        model: str,
        timeout_s: float | None = None,
        **kwargs,
    ):
        url, payload = self._request_data(
            model,
            kwargs,
            stream=False,
        )
        response = await self._send_request(url, payload, timeout_s)
        return response

    async def _generate(self, request: dict):
        return await self.chat_completion(**request)

    def stream(
        self,
        model: str,
        timeout_s: float | None = None,
        **kwargs,
    ) -> AsyncIterator[SSEEvent]:
        """Yield raw GenerateContent response events from Gemini.

        The URL, payload, and headers are prepared at the call. HTTP opens on
        first async iteration.
        """
        request = self._prepare_stream_request(model, kwargs, timeout_s)
        return self._stream_request(request)

    def _generate_stream(self, request: dict) -> AsyncIterator[SSEEvent]:
        return self.stream(
            model=request["model"],
            timeout_s=request["timeout_s"],
            **request["payload"],
        )

    async def _send_request(
        self,
        url: str,
        payload: dict,
        timeout_s: float | None = None,
    ):
        request = self._create_transport_request(url, payload, timeout_s)
        api_key = self._api_key_from_headers(request.headers)
        http_error_handler, _ = self._bound_error_handlers(api_key)
        return await async_request(
            request.url,
            headers=request.headers_dict(),
            payload=request.payload,
            timeout=request.timeout,
            http_error_handler=http_error_handler,
        )

    async def _stream_request(
        self,
        request: TransportRequest,
    ) -> AsyncIterator[SSEEvent]:
        api_key = self._api_key_from_headers(request.headers)
        http_error_handler, stream_error_handler = self._bound_error_handlers(api_key)
        events = async_stream_request(
            request.url,
            headers=request.headers_dict(),
            payload=request.payload,
            timeout=request.timeout,
            http_error_handler=http_error_handler,
            stream_error_handler=stream_error_handler,
        )
        try:
            async for event in events:
                if self._is_failed_stream_event(event):
                    stream_error_handler(event)
                yield event
        finally:
            await events.aclose()


__all__ = ["GeminiAsyncClient"]
